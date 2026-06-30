# ============================================================
# 02_nonlinear_final.R  |  모델 2: Non-linear DGP
#   Methods: DML, DML*, TMLE_fixed, TMLE_n_only, TMLE_ESS_n, TMLE4_ESS_constrained, IPW, AIPW
# ============================================================

source("00_utils.R")
source("tmle_functions_with_n_only_ess_constrained_fixed.R")  # ← fixed / n-only / ESS+n / TMLE4 함수 로드
source("oracle_learners.R")              # ← DML용 g/m oracle learner 로드

devtools::load_all("~/doubleml-for-r")
library(mlr3)
library(mlr3learners)
library(mlr3pipelines)
library(data.table)

set.seed(42)

# ============================================================
# 1) 데이터 생성
# ============================================================

generate_data <- function(n = 1000, scenario = "default") {
  x1 <- rnorm(n)
  x2 <- rnorm(n)

  p <- switch(scenario,
              "default" = plogis(sin(x1) + 0.5 * x2),
              "mild"    = plogis(2.0 * sin(x1) + x2),
              "severe"  = plogis(3.0 * sin(x1) + 1.5 * x2),
              stop("Unknown scenario.")
  )

  a        <- rbinom(n, 1, p)
  y        <- 3 * a + 2 * exp(x1) / (1 + exp(x1)) + sin(x2) + rnorm(n, sd = 0.5)
  true_ate <- 3

  list(data = data.frame(y = y, treat = a, x1 = x1, x2 = x2),
       true_ate = true_ate)
}

# ============================================================
# 2) spec → g/m 타입 결정 (02_nonlinear 전용)
#
#   correct outcome : "g2_correct_oracle" (DGP 구조 oracle outcome)
#   wrong outcome   : "g2_wrong"            (lm, 선형 misspecification)
#   correct PS      : "m2_correct_oracle" (DGP 구조 oracle PS)
#   wrong PS        : "m2_wrong"            (glm, x2 누락)
#   → fit_outcome_obj / fit_ps_obj 구현은 tmle_functions_ess_rules_clean.R 참조
# ============================================================

resolve_types <- function(spec, ...) {
  list(
    g = if (spec %in% c("both_correct", "m_wrong")) "g2_correct_oracle" else "g2_wrong",
    m = if (spec %in% c("both_correct", "g_wrong")) "m2_correct_oracle" else "m2_wrong"
  )
}

# ============================================================
# 2-1) TMLE_n_only wrapper
#
#   목적:
#   - TMLE_ESS_n의 효과를 분해하기 위한 ablation
#   - ESS multiplier 없이 n 기반 clip만 사용
#
#   clip_n = max(c_param / (sqrt(n) * log(n)), min_clip)
#
#   비교 해석:
#   - TMLE_fixed   vs TMLE_n_only : n-based clipping 자체 효과
#   - TMLE_n_only  vs TMLE_ESS_n  : ESS multiplier 추가 효과
# ============================================================

select_clip_by_n <- function(n,
                             c_param = 5,
                             min_clip = 0.005,
                             max_clip = 0.49) {
  if (is.na(n) || !is.finite(n) || n <= 1) {
    stop("n must be a finite number greater than 1.")
  }

  clip_theoretical <- c_param / (sqrt(n) * log(n))
  clip_n_only <- max(clip_theoretical, min_clip)

  min(clip_n_only, max_clip)
}

fit_one_tmle_n_only <- function(dat, spec = "both_correct",
                                seed = 123,
                                g_wrong_type = "linear",
                                m_wrong_type = "missing",
                                resolve_fn = NULL,
                                c_param = 5,
                                min_clip = 0.005,
                                bounded = FALSE) {
  set.seed(seed)

  if (is.null(resolve_fn)) {
    stop("resolve_fn must be provided.")
  }

  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)

  # Step 1: raw propensity score로 ESS ratio 계산
  # 주의: ESS ratio는 clip 선택에는 사용하지 않고, 결과 진단용으로만 저장함
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_))
  }

  g_raw <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)

  # Step 2: n-only rule로 clip 결정
  #   clip = c_param / (sqrt(n) * log(n))
  # ESS multiplier는 적용하지 않음
  n_only_clip <- select_clip_by_n(
    n = nrow(dat),
    c_param = c_param,
    min_clip = min_clip
  )

  # Step 3: 선택된 n-only clip으로 TMLE 실행
  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = n_only_clip,
                  ess_ratio = ess_ratio,
                  bounded = bounded)
}

# ============================================================
# 3) DML 한 번 실행
#    - DoubleMLData x_cols는 항상 전체 covariates
#    - wrong outcome: regr.lm (선형 misspecification)
#    - wrong PS     : classif.log_reg (x2 누락 pipeline)
# ============================================================

fit_one_dml <- function(dat, spec       = "both_correct",
                        n_folds = 5,
                        n_rep   = 1,
                        seed    = 123,
                        dml_method = c("DML", "DML_star")) {

  dml_method <- match.arg(dml_method)
  covariates <- setdiff(colnames(dat), c("y", "treat"))
  x_missing  <- setdiff(covariates, "x2")   # x2 누락 PS용

  # outcome learner
  ml_g <- if (spec %in% c("both_correct", "m_wrong")) {
    lrn_g2_correct_oracle()
  } else {
    lrn("regr.lm")
  }

  # PS learner
  ml_m <- if (spec %in% c("both_correct", "g_wrong")) {
    lrn_m2_correct_oracle()
  } else {
    # wrong: x2 누락 logistic
    as_learner(
      po("select", selector = selector_name(x_missing)) %>>%
        lrn("classif.log_reg", predict_type = "prob")
    )
  }

  dml_data <- DoubleMLData$new(
    data   = dat,
    y_col  = "y",
    d_cols = "treat",
    x_cols = covariates
  )

  set.seed(seed)
  dml_obj <- DoubleMLIRM$new(
    data               = dml_data,
    ml_g               = ml_g,
    ml_m               = ml_m,
    n_folds            = n_folds,
    n_rep              = n_rep,
    score              = "ATE",
    trimming_rule      = if (dml_method == "DML") "truncate" else "self_normalize",
    trimming_threshold = if (dml_method == "DML") 0.01 else 1e-12
  )

  dml_obj$fit()
  dml_obj
}

# ============================================================
# 4) IPW
# ============================================================

fit_one_ipw <- function(dat, spec = "both_correct", true_ate) {

  types  <- resolve_types(spec)
  ps_fit <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)

  if (is.null(ps_fit)) {
    return(data.table(estimate = NA_real_, se = NA_real_,
                      bias = NA_real_, covered = NA_integer_))
  }

  ps   <- predict_ps_obj(ps_fit, dat)
  ps   <- pmin(pmax(ps, 1e-6), 1 - 1e-6)
  keep <- ps > 0.01 & ps < 0.99

  if (sum(keep) < 5) {
    return(data.table(estimate = NA_real_, se = NA_real_,
                      bias = NA_real_, covered = NA_integer_))
  }

  ipw_estimate(Y = dat$y[keep], A = dat$treat[keep],
               ps = ps[keep], true_ate = true_ate)
}

# ============================================================
# 5) AIPW
# ============================================================

fit_one_aipw <- function(dat, spec = "both_correct", true_ate) {

  types   <- resolve_types(spec)
  ps_fit  <- tryCatch(fit_ps_obj(dat,     type = types$m), error = function(e) NULL)
  out_fit <- tryCatch(fit_outcome_obj(dat, type = types$g), error = function(e) NULL)

  if (is.null(ps_fit) || is.null(out_fit)) {
    return(data.table(estimate = NA_real_, se = NA_real_,
                      bias = NA_real_, covered = NA_integer_))
  }

  ps      <- predict_ps_obj(ps_fit, dat)
  ps      <- pmin(pmax(ps, 1e-6), 1 - 1e-6)
  mu_list <- predict_mu_obj(out_fit, dat)
  keep    <- ps > 0.01 & ps < 0.99

  if (sum(keep) < 5) {
    return(data.table(estimate = NA_real_, se = NA_real_,
                      bias = NA_real_, covered = NA_integer_))
  }

  aipw_estimate(
    Y   = dat$y[keep],       A   = dat$treat[keep],
    ps  = ps[keep],
    mu1 = mu_list$mu1[keep], mu0 = mu_list$mu0[keep],
    true_ate = true_ate
  )
}

# ============================================================
# 6) Monte Carlo
# ============================================================

run_mc_experiment <- function(R = 10, scenario = "default", n = 1000,
                              n_folds = 5, n_rep = 1) {

  specs    <- c("both_correct", "g_wrong", "m_wrong", "both_wrong")
  datasets <- lapply(seq_len(R), function(r) { set.seed(1000 + r); generate_data(n, scenario) })

  mc_loop <- function(method_label, fit_fn) {
    out <- list()
    for (sp in specs) {
      res_sp <- vector("list", R)
      for (r in seq_len(R)) {
        dat      <- datasets[[r]]$data
        true_ate <- datasets[[r]]$true_ate
        tmp <- tryCatch(fit_fn(dat, sp, r, true_ate), error = function(e) {
          message(method_label, " error | spec=", sp, " r=", r, ": ", e$message)
          data.table(estimate = NA_real_, se = NA_real_,
                     bias = NA_real_, covered = NA_integer_)
        })
        tmp$rep <- r; tmp$scenario <- scenario; tmp$spec <- sp; tmp$method <- method_label
        res_sp[[r]] <- as.data.table(tmp)
      }
      out[[sp]] <- rbindlist(res_sp, fill = TRUE)
    }
    out
  }

  # DML
  out_dml <- mc_loop("DML", function(dat, sp, r, true_ate) {
    safe_extract(fit_one_dml(dat, sp, n_folds, n_rep, 1000 + r, "DML"), true_ate)
  })

  # DML*
  out_dml_star <- mc_loop("DML*", function(dat, sp, r, true_ate) {
    safe_extract(fit_one_dml(dat, sp, n_folds, n_rep, 1000 + r, "DML_star"), true_ate)
  })

  # TMLE 1: fixed clip = 0.01
  out_tmle_fixed <- mc_loop("TMLE_fixed", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle(dat, spec = sp, clip = 0.01, seed = 1000 + r,
                   resolve_fn = resolve_types),
      true_ate
    )
  })

  # TMLE 2: n-only clipping
  #   clip = c / (sqrt(n) * log(n)), default c = 5
  #   ESS ratio는 clip 선택에는 사용하지 않고 진단용으로만 저장
  out_tmle_n_only <- mc_loop("TMLE_n_only", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle_n_only(dat, spec = sp, seed = 1000 + r,
                          resolve_fn = resolve_types,
                          c_param = 5,
                          min_clip = 0.005),
      true_ate
    )
  })

  # TMLE 3: ESS + n adaptive clipping
  #   base clip = c / (sqrt(n) * log(n)), default c = 5
  #   ESS ratio > 0.30  -> max(base clip, 0.005)
  #   ESS ratio > 0.10  -> min(2 * base clip, 0.05)
  #   ESS ratio <= 0.10 -> min(3.5 * base clip, 0.10)
  out_tmle_ess_n <- mc_loop("TMLE_ESS_n", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle_adaptive_n(dat, spec = sp, seed = 1000 + r,
                              resolve_fn = resolve_types),
      true_ate
    )
  })

  # TMLE 4: ESS-constrained clipping (proposed)
  #   base clip = c / (sqrt(n) * log(n)), default c = 5
  #   candidate grid에서 ESS(c) >= 0.10을 만족하는 가장 작은 clip 선택
  out_tmle4 <- mc_loop("TMLE4_ESS_constrained", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle_ess_constrained(dat, spec = sp, seed = 1000 + r,
                                   resolve_fn = resolve_types,
                                   c_param = 5,
                                   ess_threshold = 0.20,
                                   min_clip = 0.005,
                                   max_clip = 0.10,
                                   grid_step = 0.005,
                                   bounded = FALSE),
      true_ate
    )
  })

  # IPW
  out_ipw <- mc_loop("IPW", function(dat, sp, r, true_ate) {
    fit_one_ipw(dat, sp, true_ate)
  })

  # AIPW
  out_aipw <- mc_loop("AIPW", function(dat, sp, r, true_ate) {
    fit_one_aipw(dat, sp, true_ate)
  })

  all_res <- rbindlist(
    c(out_dml, out_dml_star,
      out_tmle_fixed, out_tmle_n_only, out_tmle_ess_n, out_tmle4,
      out_ipw, out_aipw),
    fill = TRUE
  )

  # summarise_mc + mean_clip / mean_ess_ratio
  # DML / IPW / AIPW는 clip, ess_ratio 컬럼 없으므로 NA 처리
  mean_or_na <- function(x) {
    if (length(x) == 0 || all(is.na(x))) return(NA_real_)
    mean(x, na.rm = TRUE)
  }

  summary_res <- all_res[, {
    dt <- .SD
    s  <- as.data.table(summarise_mc(dt))
    s[, mean_clip          := if ("clip"           %in% names(dt)) mean_or_na(dt[["clip"]])           else NA_real_]
    s[, mean_ess_ratio     := if ("ess_ratio"      %in% names(dt)) mean_or_na(dt[["ess_ratio"]])      else NA_real_]
    s[, mean_base_clip     := if ("base_clip"      %in% names(dt)) mean_or_na(dt[["base_clip"]])      else NA_real_]
    s[, mean_ess_after     := if ("ess_after_clip" %in% names(dt)) mean_or_na(dt[["ess_after_clip"]]) else NA_real_]
    s[, mean_ess_threshold := if ("ess_threshold"  %in% names(dt)) mean_or_na(dt[["ess_threshold"]])  else NA_real_]
    s
  }, by = .(scenario, spec, method)]

  list(raw = all_res, summary = summary_res)
}

# ============================================================
# 7) 실험 실행
# ============================================================

ns        <- c(50, 100, 500, 1000)
scenarios <- c("default", "mild", "severe")
all_results <- list()

for (n_val in ns) {
  for (sc in scenarios) {
    cat(sprintf("\n>>> [Nonlinear] n = %d | scenario = %s\n", n_val, sc))
    set.seed(123)
    res <- run_mc_experiment(R = 100, scenario = sc, n = n_val, n_folds = 5, n_rep = 1)
    key <- paste0("nonlinear_n", n_val, "_", sc)
    res$summary$n     <- n_val
    res$summary$model <- "nonlinear"
    all_results[[key]] <- res$summary
  }
}

# ============================================================
# 8) 결과 합치기 & 출력
# ============================================================

final_summary <- rbindlist(all_results, fill = TRUE)
num_cols <- intersect(c("mean_estimate", "mean_bias", "sd_estimate", "mean_se",
                        "rmse", "coverage", "mean_clip", "mean_ess_ratio",
                        "mean_base_clip", "mean_ess_after", "mean_ess_threshold"),
                      names(final_summary))
final_summary[, (num_cols) := lapply(.SD, round, 3), .SDcols = num_cols]

cat("\n=== [Nonlinear 모델] 최종 결과 ===\n")
print(final_summary)
fwrite(final_summary, "results_nonlinear.csv")
cat("\n결과 저장 완료: results_nonlinear.csv\n")
