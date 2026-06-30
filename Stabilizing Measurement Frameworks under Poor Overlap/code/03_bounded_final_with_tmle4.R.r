# ============================================================
# 03_bounded_final.R  |  모델 3: Continuous but Bounded Outcome DGP
#   Methods: DML, DML*, TMLE_fixed, TMLE_n_only, TMLE_ESS_n, IPW, AIPW
# ============================================================

source("00_utils.R")
source("tmle_functions_with_n_only_ess_constrained_fixed.R")  # ← TMLE fixed / n-only / ESS+n / TMLE4 함수 로드
source("oracle_learners.R")              # ← DML용 g/m oracle learner 로드

devtools::load_all("~/doubleml-for-r")
library(mlr3)
library(mlr3learners)
library(data.table)

set.seed(42)

# ============================================================
# 1) 데이터 생성
# ============================================================

# Outcome noise scale used in the bounded DGP.
Y_SD_BOUNDED <- 0.15

# For Y = min(max(mu + eps, 0), 1), eps ~ N(0, sigma^2),
# E[Y | W, A] is not equal to mu. This helper computes the
# post-clamping conditional mean exactly under normal noise.
e_clamp_norm <- function(mu, sigma = Y_SD_BOUNDED) {
  a <- (0 - mu) / sigma
  b <- (1 - mu) / sigma

  mu * (pnorm(b) - pnorm(a)) +
    sigma * (dnorm(a) - dnorm(b)) +
    (1 - pnorm(b))
}

.TRUE_ATE_BOUNDED <- local({
  set.seed(0)
  N  <- 1e6
  x1 <- rnorm(N)
  x2 <- rnorm(N)

  mu1 <- plogis(-0.3 + 1 + 0.8 * sin(x1) + 0.6 * cos(x2) + 0.4 * x1 * x2)
  mu0 <- plogis(-0.3 + 0 + 0.8 * sin(x1) + 0.6 * cos(x2) + 0.4 * x1 * x2)

  # Truth for the actual observed bounded outcome target:
  # E[min(max(mu1 + eps, 0), 1) - min(max(mu0 + eps, 0), 1)]
  mean(e_clamp_norm(mu1, sigma = Y_SD_BOUNDED) -
       e_clamp_norm(mu0, sigma = Y_SD_BOUNDED))
})

generate_data <- function(n = 1000, scenario = "default") {
  x1 <- rnorm(n)
  x2 <- rnorm(n)

  p <- switch(scenario,
              "default" = plogis(sin(x1) + 0.5 * x2),
              "mild"    = plogis(2.0 * sin(x1) + x2),
              "severe"  = plogis(3.0 * sin(x1) + 1.5 * x2),
              stop("Unknown scenario.")
  )

  a   <- rbinom(n, 1, p)
  mu1 <- plogis(-0.3 + 1 + 0.8 * sin(x1) + 0.6 * cos(x2) + 0.4 * x1 * x2)
  mu0 <- plogis(-0.3 + 0 + 0.8 * sin(x1) + 0.6 * cos(x2) + 0.4 * x1 * x2)
  mu  <- ifelse(a == 1, mu1, mu0)
  y   <- pmin(pmax(mu + rnorm(n, sd = Y_SD_BOUNDED), 0), 1)

  list(data     = data.frame(y = y, treat = a, x1 = x1, x2 = x2),
       true_ate = .TRUE_ATE_BOUNDED)
}

# ============================================================
# 2) spec → g/m 타입 결정 (03_bounded 전용)
#
#   correct outcome : "g3_correct_oracle" (DGP 구조 oracle outcome)
#   wrong outcome   : "g3_wrong"            (lm, 선형 misspecification)
#   correct PS      : "m3_correct_oracle" (DGP 구조 oracle PS)
#   wrong PS        : "m3_wrong"            (glm, sin 구조 무시)
#   → fit_outcome_obj / fit_ps_obj 구현은 tmle_functions_ess_rules_clean.R 참조
# ============================================================

resolve_types <- function(spec, ...) {
  list(
    g = if (spec %in% c("both_correct", "m_wrong")) "g3_correct_oracle" else "g3_wrong",
    m = if (spec %in% c("both_correct", "g_wrong")) "m3_correct_oracle" else "m3_wrong"
  )
}

# ============================================================
# 2-1) TMLE_n_only helper
#
#   Purpose:
#   - TMLE_ESS_n의 효과를 분해하기 위한 ablation method
#   - ESS multiplier 없이 n-based clipping만 적용
#
#   clip = max(c_param / (sqrt(n) * log(n)), min_clip)
#
#   비교:
#   - TMLE_fixed  vs TMLE_n_only : n-based clipping 자체 효과
#   - TMLE_n_only vs TMLE_ESS_n  : ESS multiplier 추가 효과
# ============================================================

select_clip_by_n <- function(n,
                             c_param = 5,
                             min_clip = 0.005,
                             max_clip = 0.49) {
  if (is.na(n) || !is.finite(n) || n <= 1) {
    stop("n must be a finite number greater than 1.")
  }

  clip_theoretical <- c_param / (sqrt(n) * log(n))
  clip_n_only      <- max(clip_theoretical, min_clip)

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

  # raw propensity score는 ESS diagnostic 저장용으로만 사용한다.
  # clip 선택에는 ESS ratio를 사용하지 않는다.
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_))
  }

  g_raw     <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)

  n_only_clip <- select_clip_by_n(n = nrow(dat),
                                  c_param = c_param,
                                  min_clip = min_clip)

  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = n_only_clip,
                  ess_ratio = ess_ratio,
                  bounded = bounded)
}

# ============================================================
# 3) DML / DML*
#
#   correct outcome : g3_correct_oracle
#   wrong outcome   : regr.lm     (선형 misspecification)
#   correct PS      : m3_correct_oracle
#   wrong PS        : classif.log_reg (sin 구조 무시)
# ============================================================

fit_one_dml <- function(dat, spec = "both_correct",
                        n_folds = 5, n_rep = 1, seed = 123,
                        dml_method = c("DML", "DML_star")) {

  dml_method <- match.arg(dml_method)
  covariates <- setdiff(colnames(dat), c("y", "treat"))

  dml_data <- DoubleMLData$new(dat, y_col = "y", d_cols = "treat", x_cols = covariates)

  ml_g <- if (spec %in% c("both_correct", "m_wrong")) {
    lrn_g3_correct_oracle()
  } else {
    lrn("regr.lm")
  }

  ml_m <- if (spec %in% c("both_correct", "g_wrong")) {
    lrn_m3_correct_oracle()
  } else {
    lrn("classif.log_reg", predict_type = "prob")
  }

  set.seed(seed)
  dml_obj <- DoubleMLIRM$new(
    data               = dml_data,
    ml_g               = ml_g,
    ml_m               = ml_m,
    n_folds            = n_folds,
    n_rep              = n_rep,
    score              = "ATE",
    trimming_rule      = if (dml_method == "DML") "truncate" else "self_normalize",
    trimming_threshold = 0.01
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

  aipw_estimate(Y = dat$y[keep], A = dat$treat[keep], ps = ps[keep],
                mu1 = mu_list$mu1[keep], mu0 = mu_list$mu0[keep],
                true_ate = true_ate)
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
                   resolve_fn = resolve_types, bounded = TRUE),
      true_ate
    )
  })

  # TMLE 2: n-only clipping
  #   base clip = c / (sqrt(n) * log(n)), default c = 5
  #   ESS ratio는 diagnostic으로 저장하지만, clip 선택에는 사용하지 않음
  out_tmle_n_only <- mc_loop("TMLE_n_only", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle_n_only(dat, spec = sp, seed = 1000 + r,
                          resolve_fn = resolve_types, bounded = TRUE),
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
                              resolve_fn = resolve_types, bounded = TRUE),
      true_ate
    )
  })

  # TMLE 4: ESS-constrained n-adaptive clipping (proposed)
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
                                   grid_step = 0.005, bounded = TRUE),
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
    s[, mean_clip      := if ("clip"      %in% names(dt)) mean_or_na(dt[["clip"]])      else NA_real_]
    s[, mean_ess_ratio := if ("ess_ratio" %in% names(dt)) mean_or_na(dt[["ess_ratio"]]) else NA_real_]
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
    cat(sprintf("\n>>> [Bounded] n = %d | scenario = %s\n", n_val, sc))
    set.seed(123)
    res <- run_mc_experiment(R = 100, scenario = sc, n = n_val, n_folds = 5, n_rep = 1)
    key <- paste0("bounded_n", n_val, "_", sc)
    res$summary$n     <- n_val
    res$summary$model <- "bounded"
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

cat("\n=== [Bounded Outcome 모델] 최종 결과 ===\n")
print(final_summary)
fwrite(final_summary, "results_bounded.csv")
cat("\n결과 저장 완료: results_bounded.csv\n")
