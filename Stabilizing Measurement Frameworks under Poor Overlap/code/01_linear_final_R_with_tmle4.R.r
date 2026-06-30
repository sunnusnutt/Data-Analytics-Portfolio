# ============================================================
# 01_linear_final.R  |  모델 1: Linear DGP
#   Methods: DML, DML*, TMLE_fixed, TMLE_n_only, TMLE_ESS_n, TMLE4_ESS_constrained, IPW, AIPW
# ============================================================

source("00_utils.R")
source("tmle_functions_with_n_only_ess_constrained_fixed.R")  # ← fixed / ESS+n TMLE 함수 로드
# 주의: 아래에서 TMLE_n_only 및 TMLE4_ESS_constrained wrapper를 추가 정의함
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
  x1 <- rnorm(n); x2 <- rnorm(n)

  # ── 변경 이유 ──────────────────────────────────────────────────
  # 기존: plogis(c * x1) — x1 단일 변수, 계수 0.5/2.0/5.0
  #
  # 문제 1) x2가 PS에 없으면 confounding 구조가 비현실적으로 단순함
  # 문제 2) 계수 5.0은 p가 0.001~0.999까지 가서 어떤 방법도 작동 불가
  #
  # 변경: x1, x2 모두 PS에 포함, 계수는 논문 관행 수준으로 조정
  #   default → 계수 0.5/0.5  : 충분한 overlap, E[p] ≈ 0.5
  #             Kang & Schafer (2007) 수준, 대부분의 방법이 잘 작동해야 함
  #   mild    → 계수 1.0/0.5  : moderate confounding
  #             Luque-Fernandez (2018) 등 TMLE 튜토리얼 수준
  #             p 분포가 0.1~0.9 내에 대부분 머무름
  #   severe  → 계수 2.0/1.0  : strong confounding, practical positivity 위반
  #             학계 시뮬레이션에서 "severe" 로 통용되는 범위
  #             p의 약 5~10%가 0.05 미만 또는 0.95 초과
  #             방법 간 차이가 드러나면서도 완전 붕괴는 아닌 수준
  # ───────────────────────────────────────────────────────────────
  p <- switch(scenario,
              "default" = plogis(0.5 * x1 + 0.5 * x2),
              "mild"    = plogis(1.0 * x1 + 0.5 * x2),
              "severe"  = plogis(2.0 * x1 + 1.0 * x2),
              stop("Unknown scenario.")
  )

  a        <- rbinom(n, 1, p)
  y        <- 2 * a + 1.5 * x1 + 0.8 * x2 + rnorm(n)
  true_ate <- 2

  list(data = data.frame(y = y, treat = a, x1 = x1, x2 = x2),
       true_ate = true_ate)
}

# ============================================================
# 2) spec → g/m 타입 결정 (01_linear 전용)
#
#   correct (oracle) : g1_correct_oracle / m1_correct_oracle
#   wrong            : g1_wrong (lm, X 전체 누락) / m1_wrong (glm, x2 누락)
#   → fit_outcome_obj / fit_ps_obj 구현은 tmle_functions_ess_rules_clean.R 참조
# ============================================================
resolve_types <- function(spec, ...) {
  list(
    g = if (spec %in% c("both_correct", "m_wrong")) "g1_correct_oracle" else "g1_wrong",
    m = if (spec %in% c("both_correct", "g_wrong")) "m1_correct_oracle" else "m1_wrong"
  )
}


# ============================================================
# 3) DML
# ============================================================
fit_one_dml <- function(dat, spec = "both_correct",
                        n_folds = 5, n_rep = 1, seed = 123,
                        dml_method = c("DML", "DML_star")) {

  dml_method <- match.arg(dml_method)
  covariates <- setdiff(colnames(dat), c("y", "treat"))

  dml_data <- DoubleMLData$new(dat, y_col = "y", d_cols = "treat", x_cols = covariates)

  l_g_good  <- lrn_g1_correct_oracle()
  l_m_good  <- lrn_m1_correct_oracle()
  l_g_wrong <- as_learner(
    po("select", selector = selector_name("x1")) %>>%
      lrn("regr.lm")
  )
  l_m_wrong <- as_learner(
    po("select", selector = selector_name("x1")) %>>%
      lrn("classif.log_reg", predict_type = "prob")
  )

  if (spec == "both_correct") {
    ml_g <- l_g_good;  ml_m <- l_m_good
  } else if (spec == "g_wrong") {
    ml_g <- l_g_wrong; ml_m <- l_m_good
  } else if (spec == "m_wrong") {
    ml_g <- l_g_good;  ml_m <- l_m_wrong
  } else if (spec == "both_wrong") {
    ml_g <- l_g_wrong; ml_m <- l_m_wrong
  } else {
    stop("Unknown spec.")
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
  ps_fit <- fit_ps_obj(dat, type = types$m)
  ps     <- predict_ps_obj(ps_fit, dat)
  keep   <- ps > 0.01 & ps < 0.99

  ipw_estimate(Y = dat$y[keep], A = dat$treat[keep],
               ps = ps[keep], true_ate = true_ate)
}

# ============================================================
# 5) AIPW
# ============================================================
fit_one_aipw <- function(dat, spec = "both_correct", true_ate) {

  types   <- resolve_types(spec)
  ps_fit  <- fit_ps_obj(dat,     type = types$m)
  out_fit <- fit_outcome_obj(dat, type = types$g)

  ps      <- predict_ps_obj(ps_fit, dat)
  mu_list <- predict_mu_obj(out_fit, dat)
  keep    <- ps > 0.01 & ps < 0.99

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
          data.frame(estimate=NA, se=NA, bias=NA, covered=NA)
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
    safe_extract(fit_one_dml(dat, sp, n_folds, n_rep, 1000+r, "DML"), true_ate)
  })

  # DML*
  out_dml_star <- mc_loop("DML*", function(dat, sp, r, true_ate) {
    safe_extract(fit_one_dml(dat, sp, n_folds, n_rep, 1000+r, "DML_star"), true_ate)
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

  # TMLE 4: ESS-constrained n-adaptive clipping (proposed)
  #   base clip = c / (sqrt(n) * log(n)), default c = 5
  #   candidate clip 중 ESS(c) >= 0.10을 만족하는 가장 작은 clip 선택
  out_tmle4_ess_constrained <- mc_loop("TMLE4_ESS_constrained", function(dat, sp, r, true_ate) {
    safe_extract_tmle(
      fit_one_tmle_ess_constrained(dat, spec = sp, seed = 1000 + r,
                                   resolve_fn = resolve_types,
                                   c_param = 5,
                                   ess_threshold = 0.20,
                                   min_clip = 0.005,
                                   max_clip = 0.10,
                                   grid_step = 0.005),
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
      out_tmle_fixed, out_tmle_n_only, out_tmle_ess_n, out_tmle4_ess_constrained,
      out_ipw, out_aipw),
    fill = TRUE
  )

  # summarise_mc + TMLE diagnostic means
  # DML / IPW / AIPW는 clip, ess_ratio 관련 컬럼 없으므로 NA 처리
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
    cat(sprintf("\n>>> [Linear] n = %d | scenario = %s\n", n_val, sc))
    set.seed(123)
    res <- run_mc_experiment(R=100, scenario=sc, n=n_val, n_folds=5, n_rep=1)
    key <- paste0("linear_n", n_val, "_", sc)
    res$summary$n <- n_val; res$summary$model <- "linear"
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

cat("\n=== [Linear 모델] 최종 결과 ===\n")
print(final_summary)
fwrite(final_summary, "results_linear.csv")
cat("\n결과 저장 완료: results_linear.csv\n")
