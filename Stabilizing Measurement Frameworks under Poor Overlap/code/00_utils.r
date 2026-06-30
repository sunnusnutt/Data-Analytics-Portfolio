# ============================================================
# 00_utils_add_aipw.R
# 공통 유틸 함수 - 원본 코드 그대로
# ============================================================
safe_extract <- function(dml_fit, true_ate) {
  est <- as.numeric(dml_fit$coef)
  se  <- as.numeric(dml_fit$se)
  ci  <- as.numeric(dml_fit$confint())
  data.frame(
    estimate = est,
    se       = se,
    ci_low   = ci[1],
    ci_high  = ci[2],
    bias     = est - true_ate,
    sq_error = (est - true_ate)^2,
    covered  = as.integer(ci[1] <= true_ate & true_ate <= ci[2])
  )
}


summarise_mc <- function(df_res) {
  data.frame(
    mean_estimate = mean(df_res$estimate, na.rm = TRUE),
    mean_bias     = mean(df_res$bias,     na.rm = TRUE),
    sd_estimate   = sd(df_res$estimate,   na.rm = TRUE),
    mean_se       = mean(df_res$se,       na.rm = TRUE),
    rmse          = sqrt(mean(df_res$sq_error, na.rm = TRUE)),
    coverage      = mean(df_res$covered,  na.rm = TRUE)
  )
}


# ============================================================
# IPW / AIPW 유틸 함수
# ============================================================

# ------------------------------------------------------------
# ipw_estimate()
#   IPW (Horvitz-Thompson) ATE 추정
#
#   Args:
#     Y  : numeric vector, 결과변수
#     A  : numeric vector (0/1), 처치변수
#     ps : numeric vector, 성향점수 P(A=1|X)  (0 < ps < 1)
#
#   Returns:
#     data.frame(estimate, se, ci_low, ci_high, bias, sq_error, covered)
#
#   추정량:
#     τ_IPW = (1/n) * Σ [ A*Y/ps - (1-A)*Y/(1-ps) ]
#
#   분산: sandwich (영향함수 기반)
#     φ_i = A_i*Y_i/ps_i - (1-A_i)*Y_i/(1-ps_i) - τ_IPW
#     Var(τ_IPW) ≈ (1/n^2) * Σ φ_i^2
# ------------------------------------------------------------
ipw_estimate <- function(Y, A, ps, true_ate) {
  
  n   <- length(Y)
  
  # IPW pseudo-outcomes
  po  <- A * Y / ps - (1 - A) * Y / (1 - ps)
  est <- mean(po)
  
  # sandwich 분산 (영향함수)
  phi <- po - est
  se  <- sqrt(sum(phi^2) / n^2)
  
  ci_low  <- est - qnorm(0.975) * se
  ci_high <- est + qnorm(0.975) * se
  
  data.frame(
    estimate = est,
    se       = se,
    ci_low   = ci_low,
    ci_high  = ci_high,
    bias     = est - true_ate,
    sq_error = (est - true_ate)^2,
    covered  = as.integer(ci_low <= true_ate & true_ate <= ci_high)
  )
}


# ------------------------------------------------------------
# aipw_estimate()
#   AIPW (Augmented IPW / doubly-robust) ATE 추정
#
#   Args:
#     Y     : numeric vector, 결과변수
#     A     : numeric vector (0/1), 처치변수
#     ps    : numeric vector, 성향점수 P(A=1|X)
#     mu1   : numeric vector, E[Y|A=1, X] 추정값
#     mu0   : numeric vector, E[Y|A=0, X] 추정값
#
#   Returns:
#     data.frame(estimate, se, ci_low, ci_high, bias, sq_error, covered)
#
#   추정량 (efficient influence function 기반):
#     τ_AIPW = (1/n) * Σ [ (mu1 - mu0)
#                          + A*(Y - mu1)/ps
#                          - (1-A)*(Y - mu0)/(1-ps) ]
#
#   분산: sandwich
#     φ_i = eif_i - τ_AIPW
#     Var(τ_AIPW) ≈ (1/n^2) * Σ φ_i^2
# ------------------------------------------------------------
aipw_estimate <- function(Y, A, ps, mu1, mu0, true_ate) {
  
  n   <- length(Y)
  
  # efficient influence function (EIF) per obs
  eif <- (mu1 - mu0) +
    A       * (Y - mu1) / ps -
    (1 - A) * (Y - mu0) / (1 - ps)
  
  est <- mean(eif)
  
  # sandwich 분산
  phi <- eif - est
  se  <- sqrt(sum(phi^2) / n^2)
  
  ci_low  <- est - qnorm(0.975) * se
  ci_high <- est + qnorm(0.975) * se
  
  data.frame(
    estimate = est,
    se       = se,
    ci_low   = ci_low,
    ci_high  = ci_high,
    bias     = est - true_ate,
    sq_error = (est - true_ate)^2,
    covered  = as.integer(ci_low <= true_ate & true_ate <= ci_high)
  )
}

