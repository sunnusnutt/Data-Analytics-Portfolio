# ============================================================
# tmle_functions.R
# TMLE 관련 공통 함수 모음
# 사용법: source("tmle_functions.R")
#
# 포함 함수:
#   - fit_outcome_obj()        : outcome 모델 적합
#   - predict_mu_obj()         : outcome 예측 (mu1, mu0)
#   - fit_ps_obj()             : propensity score 모델 적합
#   - predict_ps_obj()         : ps 예측
#   - compute_ess_ratio()      : ESS 비율 계산
#   - select_clip_by_ess()      : ESS ratio rule로 adaptive clip 결정 (n 미고려)
#   - select_clip_by_n()        : n-only rule로 clip 결정 (ESS multiplier 없음)
#   - select_clip_by_ess_n()    : ESS ratio + n 기반 adaptive clip 결정
#   - select_clip_by_ess_constraint(): ESS constraint를 만족하는 최소 clip 결정
#   - run_tmle_manual()        : TMLE 핵심 구현 (no H clamp)
#   - fit_one_tmle()           : TMLE (fixed clip = 0.01)
#   - fit_one_tmle_n_only()    : TMLE (n-only clip = c/(sqrt(n)log(n)))
#   - fit_one_tmle_adaptive()  : Adaptive TMLE (ESS-rule clip, n 미고려)
#   - fit_one_tmle_adaptive_n(): Adaptive TMLE (ESS-rule clip, n 고려)
#   - fit_one_tmle_ess_constrained(): Proposed ESS-constrained TMLE
#   - safe_extract_tmle()      : 결과 추출 헬퍼
#
# [Main comparison setting]
#   TMLE                 : fixed clip = 0.01, no H clamp
#   TMLE (n-only)        : n-adjusted clip = c/(sqrt(n)log(n)), no ESS multiplier
#   Adaptive TMLE        : ESS-rule clip, no H clamp
#   Adaptive TMLE (n-adj): ESS-rule + n-adjusted clip, no H clamp
#   Proposed ESS-constrained TMLE:
#       baseline clip = c_param / (sqrt(n) * log(n))
#       choose the smallest clip in a grid that satisfies ESS(c) >= tau
#       Option A default: tau = 0.10
#
#   ESS-only rule:
#     ESS ratio > 0.35  -> clip = 0.01
#     ESS ratio > 0.15  -> clip = 0.025
#     ESS ratio <= 0.15 -> clip = 0.05
#
#   n-only rule:
#     clip = max(c_param / (sqrt(n) * log(n)), min_clip)
#     ESS ratio is computed only for diagnostics, not for selecting clip.
#
#   ESS + n rule:
#     base clip = c_param / (sqrt(n) * log(n))
#     ESS ratio > 0.30  -> max(base clip, 0.005)
#     ESS ratio > 0.10  -> min(2.0 * base clip, 0.05)
#     ESS ratio <= 0.10 -> min(3.5 * base clip, 0.10)
#
#   Proposed ESS-constrained rule (Option A):
#     base clip = c_param / (sqrt(n) * log(n))
#     candidate clips = grid from capped base clip to max_clip
#     choose the smallest clip c such that clipped ESS ratio >= 0.10
#     if no candidate satisfies the ESS constraint, use max_clip.
#
# ============================================================
# [outcome g_type 타입 목록]
#
#   ── correct (original): 튜닝 파라미터 포함 flexible 모델 ──────────────
#   "g1_correct_original" : ranger(500 trees)           ← M1 linear correct
#   "g2_correct_original" : ranger(500 trees)           ← M2 nonlinear correct
#   "g3_correct_original" : ranger(500 trees)           ← M3 bounded correct
#   "g4_correct_original" : ranger(500 trees, mtry=10)  ← M4 highdim correct
#
#   ── correct (oracle): DGP 구조 직접 명시, 파라미터 없음 ───────────────
#   "g1_correct_oracle"   : lm(y ~ treat + x1 + x2)    ← M1 linear oracle
#   "g2_correct_oracle"   : lm(y ~ treat + I(plogis(x1)) + I(sin(x2)))
#                                                       ← M2 nonlinear oracle
#   "g3_correct_oracle"   : lm(y ~ treat + I(sin(x1)) + I(cos(x2)) + I(x1*x2))
#                                                       ← M3 bounded oracle
#   "g4_correct_oracle"   : lm(y ~ treat + sin(x1) + I(x2^2) + x3 + I(x6*x7) + I(abs(x8)))
#                                                       ← M4 highdim oracle
#
#   ── wrong: misspecified 모델 ──────────────────────────────────────────
#   "g1_wrong"  : lm(y ~ treat), X 전체 누락              ← M1 wrong
#   "g2_wrong"  : lm(y ~ treat + x1 + x2)              ← M2 wrong (선형 misspecified)
#   "g3_wrong"  : lm(y ~ treat + x1 + x2)              ← M3 wrong (비선형 구조 무시)
#   "g4_wrong"  : cv.glmnet(gaussian, alpha=1)          ← M4 wrong (LASSO 선형)
#
# ============================================================
# [ps m_type 타입 목록]
#
#   ── correct (original): 튜닝 파라미터 포함 flexible 모델 ──────────────
#   "m1_correct_original" : ranger(prob=TRUE, 500 trees) ← M1 linear correct
#   "m2_correct_original" : ranger(prob=TRUE, 500 trees) ← M2 nonlinear correct
#   "m3_correct_original" : ranger(prob=TRUE, 500 trees) ← M3 bounded correct
#   "m4_correct_original" : cv.glmnet(binomial, 50변수)  ← M4 highdim correct
#
#   ── correct (oracle): DGP 구조 직접 명시, 파라미터 없음 ───────────────
#   "m1_correct_oracle"   : glm(treat ~ x1 + x2, binomial)  ← M1 linear oracle
#   "m2_correct_oracle"   : glm(treat ~ I(sin(x1)) + x2, binomial) ← M2 nonlinear oracle
#   "m3_correct_oracle"   : glm(treat ~ I(sin(x1)) + x2, binomial) ← M3 bounded oracle
#   "m4_correct_oracle"   : glm(treat ~ x1 + x2 + x3 + x5, binomial) ← M4 highdim oracle
#                           (default/mild는 x3, severe는 x5 사용 → 전체 scenario cover)
#
#   ── wrong: misspecified 모델 ──────────────────────────────────────────
#   "m1_wrong"  : glm(treat ~ x1, binomial), x2 누락     ← M1 wrong (M2와 동일 패턴)
#   "m2_wrong"  : glm(treat ~ x1, binomial)             ← M2 wrong (x2 누락)
#   "m3_wrong"  : glm(treat ~ x1 + x2, binomial)        ← M3 wrong (sin 구조 무시)
#   "m4_wrong"  : glm(treat ~ x1 + x2, binomial)        ← M4 wrong (2변수만)
#
# ============================================================
# [파일별 resolve_types 권장 설정]
#   01_linear   : g correct = "g1_correct_oracle"
#                 g wrong   = "g1_wrong"  (lm, X 전체 누락)
#                 m correct = "m1_correct_oracle"
#                 m wrong   = "m1_wrong"  (glm, x2 누락)
#
#   02_nonlinear: g correct = "g2_correct_original" / "g2_correct_oracle"
#                 g wrong   = "g2_wrong"
#                 m correct = "m2_correct_original" / "m2_correct_oracle"
#                 m wrong   = "m2_wrong"
#
#   03_bounded  : g correct = "g3_correct_original" / "g3_correct_oracle"
#                 g wrong   = "g3_wrong"
#                 m correct = "m3_correct_original" / "m3_correct_oracle"
#                 m wrong   = "m3_wrong"
#
#   04_highdim  : g correct = "g4_correct_original" / "g4_correct_oracle"
#                 g wrong   = "g4_wrong"
#                 m correct = "m4_correct_original" / "m4_correct_oracle"
#                 m wrong   = "m4_wrong"
# ============================================================

library(ranger)
library(glmnet)

# ============================================================
# 1) Outcome 모델 적합 & 예측
# ============================================================

fit_outcome_obj <- function(dat, type) {
  switch(
    type,

    # ── M1 linear correct ─────────────────────────────────────────────────
    # original: ranger flexible (num.trees 튜닝)
    # oracle  : lm, DGP 선형 구조 그대로 (Y = 2A + 1.5X1 + 0.8X2 + ε)
    "g1_correct_original" = list(
      type = "ranger",
      fit  = ranger(y ~ treat + x1 + x2, data = dat, num.trees = 500)
    ),
    "g1_correct_oracle" = list(
      type = "lm",
      fit  = lm(y ~ treat + x1 + x2, data = dat)
    ),

    # ── M2 nonlinear correct ──────────────────────────────────────────────
    # original: ranger flexible
    # oracle  : lm, DGP 비선형 구조 직접 명시
    #           Y = 3A + 2·plogis(X1) + sin(X2) + ε
    "g2_correct_original" = list(
      type = "ranger",
      fit  = ranger(y ~ treat + x1 + x2, data = dat, num.trees = 500)
    ),
    "g2_correct_oracle" = list(
      type = "lm",
      fit  = lm(y ~ treat + I(plogis(x1)) + I(sin(x2)), data = dat)
    ),

    # ── M3 bounded correct ────────────────────────────────────────────────
    # original: ranger flexible
    # oracle  : lm, DGP bounded 구조 직접 명시
    #           µ_a = plogis(-0.3 + a + 0.8sin(X1) + 0.6cos(X2) + 0.4X1X2)
    #           → sin/cos/교호작용 항을 feature로 직접 포함
    "g3_correct_original" = list(
      type = "ranger",
      fit  = ranger(y ~ treat + x1 + x2, data = dat, num.trees = 500)
    ),
    "g3_correct_oracle" = list(
      type = "oracle_lm_bounded",
      fit  = lm(y ~ treat + I(sin(x1)) + I(cos(x2)) + I(x1 * x2), data = dat)
    ),

    # ── M4 highdim correct ────────────────────────────────────────────────
    # original: ranger flexible (mtry=10, min.node.size=5, 50변수 전체)
    # oracle  : lm, DGP 고차원 구조 직접 명시
    #           µ0 = sin(X1) + 0.5X2² − 0.6X3 + 0.5X6X7 + 0.3|X8|
    "g4_correct_original" = {
      covars <- setdiff(colnames(dat), "y")
      fml    <- as.formula(paste("y ~", paste(covars, collapse = " + ")))
      list(type = "ranger",
           fit  = ranger(fml, data = dat,
                         num.trees = 500, mtry = 10, min.node.size = 5))
    },
    "g4_correct_oracle" = list(
      type = "lm",
      fit  = lm(y ~ treat + I(sin(x1)) + I(x2^2) + x3 + I(x6 * x7) + I(abs(x8)),
                data = dat)
    ),

    # ── wrong 모델 ────────────────────────────────────────────────────────
    # g1_wrong: lm(y ~ treat), X 전체 누락 (confounding 구조 무시)
    "g1_wrong" = list(
      type = "lm",
      fit  = lm(y ~ treat, data = dat)
    ),

    # g2_wrong: 선형회귀, 비선형 구조 무시 (X1, X2 포함하되 lm)
    "g2_wrong" = list(
      type = "lm",
      fit  = lm(y ~ treat + x1 + x2, data = dat)
    ),

    # g3_wrong: 선형회귀, sin/cos/교호작용 구조 무시
    "g3_wrong" = list(
      type = "lm",
      fit  = lm(y ~ treat + x1 + x2, data = dat)
    ),

    # g4_wrong: LASSO 선형, 비선형 구조(sin/제곱/교호작용) 포착 불가
    "g4_wrong" = {
      X_mat  <- as.matrix(dat[, setdiff(colnames(dat), "y")])
      cv_fit <- cv.glmnet(X_mat, dat$y, alpha = 1, nfolds = 5,
                          type.measure = "mse")
      list(type      = "glmnet_g",
           fit       = cv_fit,
           col_names = colnames(X_mat))
    },

    stop("Unknown g type: ", type)
  )
}

predict_mu_obj <- function(obj, newdat) {
  dat1 <- newdat; dat1$treat <- 1
  dat0 <- newdat; dat0$treat <- 0

  if (obj$type == "mean") {
    return(list(mu1 = rep(obj$y_mean, nrow(newdat)),
                mu0 = rep(obj$y_mean, nrow(newdat))))
  }
  if (obj$type == "lm") {
    return(list(mu1 = as.numeric(predict(obj$fit, newdata = dat1)),
                mu0 = as.numeric(predict(obj$fit, newdata = dat0))))
  }
  # oracle_lm_bounded: formula 안에 I(sin/cos/교호작용)이 있으므로
  # dat1(treat=1), dat0(treat=0) 그대로 넘기면 R이 식을 재계산
  if (obj$type == "oracle_lm_bounded") {
    return(list(mu1 = as.numeric(predict(obj$fit, newdata = dat1)),
                mu0 = as.numeric(predict(obj$fit, newdata = dat0))))
  }
  if (obj$type == "ranger") {
    return(list(mu1 = as.numeric(predict(obj$fit, data = dat1)$predictions),
                mu0 = as.numeric(predict(obj$fit, data = dat0)$predictions)))
  }
  # LASSO outcome (g4_wrong)
  if (obj$type == "glmnet_g") {
    X1 <- as.matrix(dat1[, obj$col_names, drop = FALSE])
    X0 <- as.matrix(dat0[, obj$col_names, drop = FALSE])
    return(list(
      mu1 = as.numeric(predict(obj$fit, newx = X1, s = "lambda.min")),
      mu0 = as.numeric(predict(obj$fit, newx = X0, s = "lambda.min"))
    ))
  }
  stop("Unknown outcome object type.")
}

# ============================================================
# 2) Propensity score 모델 적합 & 예측
# ============================================================

fit_ps_obj <- function(dat, type) {
  # fold 내 단일 클래스 예외처리
  if (length(unique(dat$treat)) < 2) {
    return(list(type = "mean", p_mean = mean(dat$treat)))
  }

  switch(
    type,

    # ── M1 linear correct ─────────────────────────────────────────────────
    # original: ranger probability flexible
    # oracle  : glm logistic, DGP 선형 구조 그대로 (p = plogis(0.5X1 + 0.5X2))
    "m1_correct_original" = list(
      type = "ranger_prob",
      fit  = ranger(factor(treat) ~ x1 + x2, data = dat,
                    probability = TRUE, num.trees = 500)
    ),
    "m1_correct_oracle" = list(
      type = "glm",
      fit  = glm(treat ~ x1 + x2, data = dat, family = binomial())
    ),

    # ── M2 nonlinear correct ──────────────────────────────────────────────
    # original: ranger probability flexible (sin(X1) 비선형 포착)
    # oracle  : glm logistic, DGP의 sin(x1) 구조 직접 명시
    "m2_correct_original" = list(
      type = "ranger_prob",
      fit  = ranger(factor(treat) ~ x1 + x2, data = dat,
                    probability = TRUE, num.trees = 500)
    ),
    "m2_correct_oracle" = list(
      type = "glm",
      fit  = glm(treat ~ I(sin(x1)) + x2, data = dat, family = binomial())
    ),

    # ── M3 bounded correct ────────────────────────────────────────────────
    # original: ranger probability flexible (sin(X1) 비선형 포착)
    # oracle  : glm logistic, DGP의 sin(x1) 구조 직접 명시
    "m3_correct_original" = list(
      type = "ranger_prob",
      fit  = ranger(factor(treat) ~ x1 + x2, data = dat,
                    probability = TRUE, num.trees = 500)
    ),
    "m3_correct_oracle" = list(
      type = "glm",
      fit  = glm(treat ~ I(sin(x1)) + x2, data = dat, family = binomial())
    ),

    # ── M4 highdim correct ────────────────────────────────────────────────
    # original: cv.glmnet(binomial) 50변수 전체 LASSO
    # oracle  : glm logistic, DGP 핵심 변수만 명시
    #           default/mild: x1,x2,x3; severe: x1,x2,x5
    #           x1,x2,x3,x5를 포함하면 모든 scenario에서 correctly specified
    "m4_correct_original" = {
      X_mat  <- as.matrix(dat[, setdiff(colnames(dat), c("y", "treat"))])
      cv_fit <- cv.glmnet(X_mat, dat$treat, family = "binomial", alpha = 1,
                          nfolds = 5, type.measure = "deviance")
      list(type      = "glmnet_m",
           fit       = cv_fit,
           col_names = colnames(X_mat))
    },
    "m4_correct_oracle" = list(
      type = "glm",
      fit  = glm(treat ~ x1 + x2 + x3 + x5, data = dat, family = binomial())
    ),

    # ── wrong 모델 ────────────────────────────────────────────────────────
    # m1_wrong: glm(treat ~ x1, binomial), x2 누락 (M2 m_wrong과 동일 패턴)
    "m1_wrong" = list(
      type = "glm",
      fit  = glm(treat ~ x1, data = dat, family = binomial())
    ),

    # m2_wrong: logistic, x2 누락 (DGP에서 x2가 PS에 영향)
    "m2_wrong" = list(
      type = "glm",
      fit  = glm(treat ~ x1, data = dat, family = binomial())
    ),

    # m3_wrong: logistic, sin(x1) 비선형 구조 무시
    "m3_wrong" = list(
      type = "glm",
      fit  = glm(treat ~ x1 + x2, data = dat, family = binomial())
    ),

    # m4_wrong: logistic, x1+x2만 사용 (50변수 중 핵심 변수 누락)
    "m4_wrong" = list(
      type = "glm",
      fit  = glm(treat ~ x1 + x2, data = dat, family = binomial())
    ),

    stop("Unknown m type: ", type)
  )
}

predict_ps_obj <- function(obj, newdat) {
  if (obj$type == "mean") return(rep(obj$p_mean, nrow(newdat)))
  if (obj$type == "glm")  return(as.numeric(predict(obj$fit, newdata = newdat,
                                                     type = "response")))
  if (obj$type == "ranger_prob") {
    pred <- predict(obj$fit, data = newdat)$predictions
    col  <- if ("1" %in% colnames(pred)) "1" else colnames(pred)[2]
    return(as.numeric(pred[, col]))
  }
  # LASSO PS (m4_correct_original)
  if (obj$type == "glmnet_m") {
    X_new <- as.matrix(newdat[, obj$col_names, drop = FALSE])
    return(as.numeric(predict(obj$fit, newx = X_new,
                              s = "lambda.min", type = "response")))
  }
  stop("Unknown propensity object type.")
}

# ============================================================
# 3) ESS 계산 & clip 후보 결정
# ============================================================

compute_ess_ratio <- function(g_raw, treat) {
  g_raw       <- pmin(pmax(g_raw, 1e-6), 1 - 1e-6)
  ESS_treated <- sum(treat / g_raw)^2        / sum(treat / g_raw^2)
  ESS_control <- sum((1 - treat) / (1 - g_raw))^2 / sum((1 - treat) / (1 - g_raw)^2)
  min(ESS_treated, ESS_control) / length(treat)
}

select_clip_by_ess <- function(ess_ratio,
                               ess_high = 0.35,
                               ess_mid  = 0.15,
                               clip_high = 0.01,
                               clip_mid  = 0.025,
                               clip_low  = 0.05) {
  # ESS-only adaptive clipping rule (n 미고려)
  #   ESS ratio > 0.35              -> acceptable overlap: clip = 0.01
  #   0.15 < ESS ratio <= 0.35      -> moderate overlap degradation: clip = 0.025
  #   ESS ratio <= 0.15             -> severe weight concentration: clip = 0.05
  if (is.na(ess_ratio) || !is.finite(ess_ratio)) return(clip_high)
  if (ess_ratio > ess_high) return(clip_high)
  if (ess_ratio > ess_mid)  return(clip_mid)
  clip_low
}


select_clip_by_n <- function(n,
                             c_param = 5,
                             min_clip = 0.005,
                             max_clip = 0.49) {
  # n-only clipping rule
  #   clip = c / (sqrt(n) * log(n))
  # ESS ratio를 사용하지 않고, 표본크기 n만으로 clip을 결정한다.
  # This is the ablation version needed to separate:
  #   (i) sample-size-dependent clipping effect
  #   (ii) ESS multiplier effect in select_clip_by_ess_n().
  if (is.na(n) || !is.finite(n) || n <= 1) {
    stop("n must be a finite number greater than 1.")
  }

  clip_theoretical <- c_param / (sqrt(n) * log(n))
  clip_n_only <- max(clip_theoretical, min_clip)

  # numerical safety: clip should remain below 0.5
  min(clip_n_only, max_clip)
}

select_clip_by_ess_n <- function(ess_ratio, n,
                                 ess_high = 0.30, ess_mid = 0.10,
                                 c_param = 5,
                                 min_clip = 0.005,
                                 clip_mid_cap = 0.05,
                                 clip_low_cap = 0.10) {
  # ESS + n adaptive clipping rule
  # Base truncation level follows the sample-size-adjusted form
  #   c / (sqrt(n) * log(n)).
  # When ESS ratio is low, we multiply the base clipping level to
  # prioritize finite-sample variance control under poor overlap.
  if (is.na(n) || !is.finite(n) || n <= 1) {
    stop("n must be a finite number greater than 1.")
  }

  clip_theoretical <- c_param / (sqrt(n) * log(n))

  if (is.na(ess_ratio) || !is.finite(ess_ratio)) {
    return(max(clip_theoretical, min_clip))
  }
  if (ess_ratio > ess_high) {
    # overlap 좋음 -> theoretical optimal 사용, 너무 작아지면 floor 적용
    return(max(clip_theoretical, min_clip))
  }
  if (ess_ratio > ess_mid) {
    # 중간 overlap degradation -> theoretical의 약 2배
    return(min(clip_theoretical * 2, clip_mid_cap))
  }
  # severe overlap degradation -> theoretical의 약 3.5배
  return(min(clip_theoretical * 3.5, clip_low_cap))
}


compute_ess_ratio_at_clip <- function(g_raw, treat, clip) {
  # 주어진 clip을 적용한 propensity score에서 ESS ratio를 계산한다.
  # ESS-constrained rule에서 candidate clip별 안정성을 평가하기 위한 helper.
  if (is.na(clip) || !is.finite(clip) || clip <= 0 || clip >= 0.5) {
    stop("clip must be a finite number in (0, 0.5).")
  }

  g_clip <- pmin(pmax(g_raw, clip), 1 - clip)
  compute_ess_ratio(g_clip, treat)
}

select_clip_by_ess_constraint <- function(g_raw, treat, n,
                                          c_param = 5,
                                          ess_threshold = 0.10,
                                          min_clip = 0.005,
                                          max_clip = 0.10,
                                          grid_step = 0.005) {
  # Proposed ESS-constrained n-adaptive clipping rule (Option A).
  #
  # Baseline은 기존 sample-size-dependent rule:
  #   c_n = c_param / (sqrt(n) * log(n))
  #
  # 단, 작은 n에서 c_n이 과도하게 커질 수 있으므로 max_clip으로 cap을 둔다.
  # 이후 candidate grid에서 clipped ESS ratio가 ess_threshold 이상이 되는
  # 가장 작은 clip을 선택한다.
  #
  # 해석:
  #   - 기존 n-only clip보다 불필요하게 크게 자르지 않음
  #   - ESS 안정성 조건을 만족하지 못하면 필요한 만큼만 clip 증가
  #   - Option A default: ESS ratio >= 0.10

  if (is.na(n) || !is.finite(n) || n <= 1) {
    stop("n must be a finite number greater than 1.")
  }
  if (is.na(ess_threshold) || !is.finite(ess_threshold) ||
      ess_threshold <= 0 || ess_threshold >= 1) {
    stop("ess_threshold must be a finite number in (0, 1).")
  }
  if (is.na(min_clip) || is.na(max_clip) || min_clip <= 0 ||
      max_clip >= 0.5 || min_clip > max_clip) {
    stop("Require 0 < min_clip <= max_clip < 0.5.")
  }
  if (is.na(grid_step) || !is.finite(grid_step) || grid_step <= 0) {
    stop("grid_step must be positive.")
  }

  g_raw <- pmin(pmax(g_raw, 1e-6), 1 - 1e-6)

  base_clip <- c_param / (sqrt(n) * log(n))
  base_clip <- max(base_clip, min_clip)
  base_clip <- min(base_clip, max_clip)

  grid <- sort(unique(c(base_clip, seq(min_clip, max_clip, by = grid_step), max_clip)))
  grid <- grid[grid >= base_clip - 1e-12]

  ess_values <- vapply(
    grid,
    function(cc) compute_ess_ratio_at_clip(g_raw = g_raw, treat = treat, clip = cc),
    numeric(1)
  )

  ok <- which(ess_values >= ess_threshold)

  if (length(ok) == 0) {
    best_clip <- max_clip
  } else {
    best_clip <- grid[min(ok)]
  }

  attr(best_clip, "base_clip") <- base_clip
  attr(best_clip, "ess_threshold") <- ess_threshold
  attr(best_clip, "ess_after_clip") <- compute_ess_ratio_at_clip(g_raw, treat, best_clip)
  best_clip
}

# ============================================================
# 4) TMLE 핵심 구현 (targeting step 포함)
#
#   Args:
#     dat          : data.frame (y, treat, covariates)
#     g_type       : outcome 모델 타입 ("correct"/"linear"/"missing"/...)
#     m_type       : ps 모델 타입
#     clip         : ps 클리핑 임계값
#     ess_ratio    : 기록용 (계산은 외부에서)
#
#   Returns: list(estimate, se, clip, ess_ratio)
# ============================================================

run_tmle_manual <- function(dat, g_type, m_type,
                            clip = 0.01, ess_ratio = NA_real_,
                            bounded = FALSE, y_eps = 1e-4) {
  # bounded = TRUE  : logit-scale targeting (bounded outcome 전용)
  #   - mu를 logit 변환 후 targeting step 수행
  #   - 역변환(plogis) 후 추정량 및 IC 계산
  #   → Y ≈ mu_star일 때 IC 분산이 0으로 collapse하는 문제를 방지
  #
  # bounded = FALSE : 기존 방식 (original scale targeting)
  n <- nrow(dat)
  
  fit_g <- tryCatch(fit_outcome_obj(dat, type = g_type), error = function(e) NULL)
  fit_m <- tryCatch(fit_ps_obj(dat,     type = m_type),  error = function(e) NULL)
  
  if (is.null(fit_g) || is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = clip, ess_ratio = ess_ratio))
  }
  
  mu_list  <- predict_mu_obj(fit_g, dat)
  mu1      <- mu_list$mu1
  mu0      <- mu_list$mu0
  
  g_hat    <- pmin(pmax(predict_ps_obj(fit_m, dat), clip), 1 - clip)
  H        <- ifelse(dat$treat == 1, 1 / g_hat, -1 / (1 - g_hat))
  H1       <-  1 / g_hat
  H0       <- -1 / (1 - g_hat)

  if (bounded) {
    # ── Logit-scale targeting (bounded outcome 표준 방식) ─────────────────
    # 올바른 targeting submodel:
    #   glm(Y ~ offset(qlogis(mu)) + H - 1, family = binomial)
    # lm(logit_resid ~ H)는 score equation을 정확히 풀지 못함 (동치 아님)
    Y_clamp   <- pmin(pmax(dat$y, y_eps), 1 - y_eps)
    mu1_clamp <- pmin(pmax(mu1,   y_eps), 1 - y_eps)
    mu0_clamp <- pmin(pmax(mu0,   y_eps), 1 - y_eps)
    mu_clamp  <- ifelse(dat$treat == 1, mu1_clamp, mu0_clamp)

    # targeting step: logistic submodel with offset
    eps <- tryCatch(
      as.numeric(coef(glm(Y_clamp ~ offset(qlogis(mu_clamp)) + H - 1,
                          family = binomial()))),
      error = function(e) 0
    )
    if (length(eps) == 0 || is.na(eps)) eps <- 0

    # logit scale에서 eps 업데이트 후 역변환
    mu1_star <- plogis(qlogis(mu1_clamp) + eps * H1)
    mu0_star <- plogis(qlogis(mu0_clamp) + eps * H0)
    mu_star  <- ifelse(dat$treat == 1, mu1_star, mu0_star)

    psi <- mean(mu1_star - mu0_star, na.rm = TRUE)
    IC  <- H * (dat$y - mu_star) + (mu1_star - mu0_star) - psi
    se  <- sd(IC, na.rm = TRUE) / sqrt(n)

  } else {
    # ── Original-scale targeting (기존 방식) ─────────────────────────────
    mu       <- ifelse(dat$treat == 1, mu1, mu0)

    eps <- tryCatch(as.numeric(coef(lm(I(dat$y - mu) ~ -1 + H))),
                    error = function(e) 0)
    if (length(eps) == 0 || is.na(eps)) eps <- 0

    mu1_star <- mu1 + eps * H1
    mu0_star <- mu0 + eps * H0
    mu_star  <- ifelse(dat$treat == 1, mu1_star, mu0_star)

    psi <- mean(mu1_star - mu0_star, na.rm = TRUE)
    IC  <- H * (dat$y - mu_star) + (mu1_star - mu0_star) - psi
    se  <- sd(IC, na.rm = TRUE) / sqrt(n)
  }
  
  list(estimate = psi, se = se, clip = clip, ess_ratio = ess_ratio)
}

# ============================================================
# 5) fit_one_tmle() — fixed clip = 0.01
# ============================================================

fit_one_tmle <- function(dat, spec = "both_correct",
                         clip = 0.01, seed = 123,
                         g_wrong_type = "linear",
                         m_wrong_type = "missing",
                         resolve_fn = NULL,
                         bounded = FALSE) {
  set.seed(seed)
  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)
  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = clip,
                  bounded = bounded)
}


# ============================================================
# 6) fit_one_tmle_n_only() — n-only rule clip, no ESS multiplier
# ============================================================

fit_one_tmle_n_only <- function(dat, spec = "both_correct",
                                seed = 123,
                                g_wrong_type = "linear",
                                m_wrong_type = "missing",
                                resolve_fn = NULL,
                                c_param = 5,
                                min_clip = 0.005,
                                bounded = FALSE) {
  set.seed(seed)
  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)

  # Step 1: raw propensity score로 ESS ratio 계산
  # 주의: 여기서 ESS ratio는 clip 선택에는 사용하지 않고, 결과 진단용으로만 저장한다.
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_))
  }

  g_raw     <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)

  # Step 2: n-only rule로 clip 결정
  #   clip = c_param / (sqrt(n) * log(n))
  # ESS multiplier는 적용하지 않는다.
  n_only_clip <- select_clip_by_n(n = nrow(dat),
                                  c_param = c_param,
                                  min_clip = min_clip)

  # Step 3: 선택된 n-only clip으로 TMLE 실행
  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = n_only_clip,
                  ess_ratio = ess_ratio,
                  bounded = bounded)
}

# ============================================================
# 7) fit_one_tmle_adaptive() — ESS-only rule clip, no H clamp
# ============================================================

fit_one_tmle_adaptive <- function(dat, spec = "both_correct",
                                  seed = 123,
                                  g_wrong_type = "linear",
                                  m_wrong_type = "missing",
                                  resolve_fn = NULL,
                                  ess_high = 0.35,
                                  ess_mid  = 0.15,
                                  clip_high = 0.01,
                                  clip_mid  = 0.025,
                                  clip_low  = 0.05,
                                  bounded = FALSE) {
  set.seed(seed)
  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)
  
  # Step 1: raw propensity score로 ESS ratio 계산
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_))
  }
  
  g_raw     <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)
  
  # Step 2: ESS-only rule로 clip 결정
  best_clip <- select_clip_by_ess(ess_ratio,
                                  ess_high = ess_high,
                                  ess_mid  = ess_mid,
                                  clip_high = clip_high,
                                  clip_mid  = clip_mid,
                                  clip_low  = clip_low)
  
  # Step 3: 선택된 clip으로 TMLE 실행
  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = best_clip,
                  ess_ratio = ess_ratio,
                  bounded = bounded)
}

# ============================================================
# 8) fit_one_tmle_adaptive_n() — ESS + n rule clip, no H clamp
# ============================================================

fit_one_tmle_adaptive_n <- function(dat, spec = "both_correct",
                                    seed = 123,
                                    g_wrong_type = "linear",
                                    m_wrong_type = "missing",
                                    resolve_fn = NULL,
                                    ess_high = 0.30,
                                    ess_mid  = 0.10,
                                    c_param = 5,
                                    min_clip = 0.005,
                                    clip_mid_cap = 0.05,
                                    clip_low_cap = 0.10,
                                    bounded = FALSE) {
  set.seed(seed)
  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)
  
  # Step 1: raw propensity score로 ESS ratio 계산
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_))
  }
  
  g_raw     <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)
  
  # Step 2: ESS + n rule로 clip 결정
  best_clip <- select_clip_by_ess_n(ess_ratio = ess_ratio,
                                    n = nrow(dat),
                                    ess_high = ess_high,
                                    ess_mid  = ess_mid,
                                    c_param = c_param,
                                    min_clip = min_clip,
                                    clip_mid_cap = clip_mid_cap,
                                    clip_low_cap = clip_low_cap)
  
  # Step 3: 선택된 clip으로 TMLE 실행
  run_tmle_manual(dat,
                  g_type = types$g,
                  m_type = types$m,
                  clip = best_clip,
                  ess_ratio = ess_ratio,
                  bounded = bounded)
}


# ============================================================
# 9) fit_one_tmle_ess_constrained() — Proposed ESS-constrained TMLE
# ============================================================

fit_one_tmle_ess_constrained <- function(dat, spec = "both_correct",
                                         seed = 123,
                                         g_wrong_type = "linear",
                                         m_wrong_type = "missing",
                                         resolve_fn = NULL,
                                         c_param = 5,
                                         ess_threshold = 0.10,
                                         min_clip = 0.005,
                                         max_clip = 0.10,
                                         grid_step = 0.005,
                                         bounded = FALSE) {
  set.seed(seed)
  types <- resolve_fn(spec, g_wrong_type, m_wrong_type)

  # Step 1: raw propensity score와 raw ESS ratio 계산
  fit_m <- tryCatch(fit_ps_obj(dat, type = types$m), error = function(e) NULL)
  if (is.null(fit_m)) {
    return(list(estimate = NA_real_, se = NA_real_,
                clip = NA_real_, ess_ratio = NA_real_,
                ess_after_clip = NA_real_, ess_threshold = ess_threshold))
  }

  g_raw     <- pmin(pmax(predict_ps_obj(fit_m, dat), 1e-6), 1 - 1e-6)
  ess_ratio <- compute_ess_ratio(g_raw, dat$treat)

  # Step 2: ESS-constrained rule로 clip 선택
  #   choose smallest clip c such that ESS(c) >= ess_threshold
  best_clip <- select_clip_by_ess_constraint(
    g_raw = g_raw,
    treat = dat$treat,
    n = nrow(dat),
    c_param = c_param,
    ess_threshold = ess_threshold,
    min_clip = min_clip,
    max_clip = max_clip,
    grid_step = grid_step
  )

  ess_after_clip <- as.numeric(attr(best_clip, "ess_after_clip"))
  best_clip <- as.numeric(best_clip)

  # Step 3: 선택된 clip으로 TMLE 실행
  out <- run_tmle_manual(dat,
                         g_type = types$g,
                         m_type = types$m,
                         clip = best_clip,
                         ess_ratio = ess_ratio,
                         bounded = bounded)

  # 결과 진단용 metadata 추가
  out$ess_after_clip <- ess_after_clip
  out$ess_threshold  <- ess_threshold
  out
}

# ============================================================
# 10) safe_extract_tmle() — 결과 추출
# ============================================================


safe_extract_tmle <- function(fit, true_ate) {
  # fit list에 특정 metadata가 없으면 as.numeric(NULL)이 numeric(0)을 반환해서
  # data.frame(...): arguments imply differing number of rows: 1, 0 오류가 난다.
  # 따라서 모든 값을 반드시 길이 1 numeric scalar로 변환한다.
  safe_scalar <- function(x, default = NA_real_) {
    out <- tryCatch(as.numeric(x), error = function(e) default)
    if (length(out) == 0) return(default)
    out <- out[1]
    if (is.nan(out)) return(default)
    out
  }

  est     <- safe_scalar(fit$estimate)
  se      <- safe_scalar(fit$se)
  true    <- safe_scalar(true_ate)

  ci_low  <- est - qnorm(0.975) * se
  ci_high <- est + qnorm(0.975) * se

  covered_val <- if (is.na(est) || is.na(se) || is.na(true)) {
    NA_integer_
  } else {
    as.integer(ci_low <= true & true <= ci_high)
  }

  data.frame(
    estimate  = est,
    se        = se,
    ci_low    = ci_low,
    ci_high   = ci_high,
    bias      = est - true,
    sq_error  = (est - true)^2,
    covered   = covered_val,
    clip      = safe_scalar(fit$clip),
    ess_ratio = safe_scalar(fit$ess_ratio),
    base_clip = safe_scalar(fit$base_clip),
    ess_after_clip = safe_scalar(fit$ess_after_clip),
    ess_threshold  = safe_scalar(fit$ess_threshold)
  )
}