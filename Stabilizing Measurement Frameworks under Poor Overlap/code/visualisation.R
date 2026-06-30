# =============================================================================
# MEPS 인과추론 방법론 비교 — 모델 사양별 시나리오 평가
#
# 시나리오:
#   1. both_correct  : PS correct (ranger)    + Outcome correct (ranger)
#   2. ps_wrong      : PS wrong (GLM 2변수)   + Outcome correct (ranger)
#   3. both_wrong    : PS wrong (GLM 2변수)   + Outcome wrong (GLM 선형)
#
# 방법론: IPW, AIPW, DML, DML*, TMLE_fixed, TMLE_n_only, TMLE_ESS_n, TMLE4_ESS_constrained
# =============================================================================

# ── 0. 소스 및 패키지 로드 ────────────────────────────────────────────────────
setwd('/Users/sunnusnutt/Desktop/26-1/한국통계학회/final_code')

source("00_utils.r")                                          # ipw_estimate, aipw_estimate 포함
source("tmle_functions_with_n_only_ess_constrained_fixed.R.r")
source("oracle_learners.R.r")
devtools::load_all("~/doubleml-for-r")                        # DML* self_normalize 포함

suppressPackageStartupMessages({
  library(readr); library(haven); library(dplyr); library(tidyr)
  library(data.table); library(ranger); library(glmnet)
  library(mlr3); library(mlr3learners); library(mlr3pipelines)
  library(DoubleML)
  library(ggplot2); library(purrr); library(openxlsx)
})

set.seed(2025)


# ── 1. 데이터 로드 및 전처리 ─────────────────────────────────────────────────
source("https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h251/h251ru.txt")

covars <- c(
  "AGE23X", "SEX", "RACETHX", "EDUCYR",
  "POVCAT23", "MARRY23X",
  "HIBPDX", "CHDDX", "DIABDX_M18", "ASTHDX"
)

dat_raw <- h251 %>%
  mutate(
    treat = ifelse(INSCOV23 == 1, 1, 0),
    Y     = log(TOTEXP23 + 1)
  ) %>%
  select(Y, treat, all_of(covars)) %>%
  na.omit()

# --------------------------------------------------
# positivity violation 유도용 subsample
# --------------------------------------------------

ps_fit <- glm(
  treat ~ AGE23X + SEX + POVCAT23 + MARRY23X,
  data = dat_raw,
  family = binomial()
)

dat_raw$ps_est <- predict(ps_fit, type = "response")

n_target <- 500

dat_small <- dat_raw %>%
  arrange(pmin(ps_est, 1 - ps_est)) %>%
  slice(1:n_target) %>%
  select(-ps_est)

cat("Subsample n =", nrow(dat_small), "\n")
cat("Treatment 분포:\n")
print(prop.table(table(dat_small$treat)))

cat("분석 샘플 수:", nrow(dat_raw), "\n")
cat("Treatment 분포:\n"); print(prop.table(table(dat_raw$treat)))


# ── 2. 두 가지 형식의 데이터 준비 ────────────────────────────────────────────
#
# [A] dat_tmle : 컬럼명 y, a  (TMLE 계열 — fit_ps_obj/run_tmle_manual 내부 참조)
# [B] dat_dml  : 컬럼명 Y, treat + 더미변수 행렬 (DML — DoubleMLData)
# [C] dat_raw  : 원본 컬럼명 유지 (IPW/AIPW — nuisance 직접 fitting)

# [A] dat_tmle
X_mat <- model.matrix(~ . - Y - treat - 1, data = dat_small)

dat_tmle <- as.data.frame(X_mat)

dat_tmle$y     <- dat_small$Y
dat_tmle$treat <- dat_small$treat

stopifnot(all(c("y","treat") %in% names(dat_tmle)))

cat("dat_tmle 준비 완료 (y, a 확인)\n")

# [B] dat_dml (DML용: Y, treat 컬럼명 유지)
dat_dml        <- as.data.frame(X_mat)
dat_dml$Y      <- dat_small$Y
dat_dml$treat  <- dat_small$treat


# ── 3. MEPS용 nuisance 모델 타입 정의 ────────────────────────────────────────
#
# fit_outcome_obj() / fit_ps_obj() 에 넘길 type 문자열.
# 이 파일에서 새로운 switch 분기를 직접 추가할 수 없으므로,
# tmle_functions 파일의 switch()에 이미 있는 타입 중 MEPS에 적합한 것을 사용:
#
#   PS correct  → "m1_correct_original" (ranger, probability)
#                 → dat_tmle 컬럼에서 x1/x2 대신 더미변수 전체를 사용하므로
#                   ranger는 formula 없이 전체 공변량을 자동 학습
#   PS wrong    → MEPS 전용 GLM (나이+성별만 사용) → 아래에서 재정의
#   Outcome correct → "g1_correct_original" (ranger, 전체 공변량)
#   Outcome wrong   → MEPS 전용 GLM (선형 misspecified) → 아래에서 재정의
#
# ▶ 핵심: fit_ps_obj / fit_outcome_obj 의 switch에 없는 타입은
#          이 스크립트에서 직접 monkey-patch 한다.

# ── 3-1. fit_outcome_obj에 MEPS 타입 추가 (monkey-patch) ─────────────────────
# 기존 함수를 래핑하여 MEPS 전용 타입을 앞에서 처리
local({
  
  original_fit_outcome_obj <- fit_outcome_obj
  
  fit_outcome_obj <<- function(dat, type){
    
    switch(
      
      type,
      
      "meps_g_correct" = {
        
        covars <- setdiff(
          names(dat),
          c("y","treat")
        )
        
        fml <- as.formula(
          paste(
            "y ~ treat +",
            paste(covars, collapse=" + ")
          )
        )
        
        list(
          type="lm",
          fit=lm(fml,data=dat)
        )
      },
      
      "meps_g_wrong" = {
        
        age_col <- grep("^AGE23X", names(dat), value=TRUE)[1]
        sex_col <- grep("^SEX", names(dat), value=TRUE)[1]
        
        fml <- as.formula(
          paste(
            "y ~ treat +",
            paste(c(age_col, sex_col), collapse=" + ")
          )
        )
        
        list(
          type="lm",
          fit=lm(fml,data=dat)
        )
      },
      
      original_fit_outcome_obj(dat,type)
    )
  }
  
})
# ── 3-2. fit_ps_obj에 MEPS 타입 추가 (monkey-patch) ──────────────────────────
local({
  
  original_fit_ps_obj <- fit_ps_obj
  
  fit_ps_obj <<- function(dat,type){
    
    if(length(unique(dat$treat)) < 2){
      return(
        list(
          type="mean",
          p_mean=mean(dat$treat)
        )
      )
    }
    
    switch(
      
      type,
      
      "meps_m_correct" = {
        
        covars <- setdiff(
          names(dat),
          c("y","treat")
        )
        
        fml <- as.formula(
          paste(
            "treat ~",
            paste(covars, collapse=" + ")
          )
        )
        
        list(
          type="glm",
          fit=glm(
            fml,
            family=binomial(),
            data=dat
          )
        )
      },
      
      "meps_m_wrong" = {
        
        age_col <- grep("^AGE23X", names(dat), value=TRUE)[1]
        sex_col <- grep("^SEX", names(dat), value=TRUE)[1]
        
        fml <- as.formula(
          paste(
            "treat ~",
            paste(c(age_col, sex_col), collapse=" + ")
          )
        )
        
        list(
          type="glm",
          fit=glm(
            fml,
            family=binomial(),
            data=dat
          )
        )
      },
      
      original_fit_ps_obj(dat,type)
    )
  }
  
})
cat("MEPS용 nuisance 타입 등록 완료\n")


# ── 4. 시나리오별 resolve_spec ────────────────────────────────────────────────
#
# fit_one_tmle*(resolve_fn = ...) 이 호출하는 함수.
# spec 문자열에 따라 g_type, m_type 반환.

make_resolve_spec <- function() {
  function(spec, g_wrong_type = NULL, m_wrong_type = NULL) {
    switch(
      spec,
      "both_correct" = list(g = "meps_correct",    m = "meps_ps_correct"),
      "ps_wrong"     = list(g = "meps_correct",    m = "meps_ps_wrong"),
      "both_wrong"   = list(g = "meps_wrong",       m = "meps_ps_wrong"),
      stop("Unknown spec: ", spec)
    )
  }
}

resolve_spec <- function(
    spec,
    g_wrong_type=NULL,
    m_wrong_type=NULL
){
  
  switch(
    
    spec,
    
    "both_correct" =
      list(
        g="meps_g_correct",
        m="meps_m_correct"
      ),
    
    "ps_wrong" =
      list(
        g="meps_g_correct",
        m="meps_m_wrong"
      ),
    
    "outcome_wrong" =
      list(
        g="meps_g_wrong",
        m="meps_m_correct"
      ),
    
    "both_wrong" =
      list(
        g="meps_g_wrong",
        m="meps_m_wrong"
      ),
    
    stop(spec)
  )
}


# ── 5. DML용 mlr3 learner (시나리오별) ───────────────────────────────────────
#
# DoubleMLIRM은 mlr3 learner를 사용하므로 시나리오별로 별도 정의.

make_dml_learners <- function(spec) {
  switch(
    spec,
    "both_correct" = list(
      ml_g = lrn("regr.ranger",    num.trees = 500, min.node.size = 5),
      ml_m = lrn("classif.ranger", predict_type = "prob",
                 num.trees = 500, min.node.size = 5)
    ),
    "ps_wrong" = list(
      ml_g = lrn("regr.ranger",    num.trees = 500, min.node.size = 5),
      ml_m = lrn("classif.log_reg")   # logistic regression (GLM)
    ),
    "both_wrong" = list(
      ml_g = lrn("regr.lm"),          # 선형회귀 (misspecified)
      ml_m = lrn("classif.log_reg")
    ),
    stop("Unknown spec: ", spec)
  )
}


# ── 6. IPW/AIPW용 nuisance fitting 함수 ──────────────────────────────────────
#
# dat_dml 기준 (Y, treat, 더미변수)

get_Xmat_dml <- function(dat) {
  as.matrix(dat[, setdiff(names(dat), c("Y", "treat"))])
}

fit_nuisance_for_ipw_aipw <- function(spec) {
  
  cat(sprintf("  nuisance fitting [%s]...\n", spec))
  
  X  <- get_Xmat_dml(dat_dml)
  Y  <- dat_dml$Y
  A  <- dat_dml$treat
  Xt <- cbind(treat = A, X)
  
  if (spec == "both_correct") {
    # PS: ranger probability
    ps_mod <- ranger(
      dependent.variable.name = "treat",
      data = data.frame(treat = factor(A), X),
      probability = TRUE, num.trees = 500, min.node.size = 5
    )
    ps <- predict(ps_mod, data = data.frame(treat = factor(A), X))$predictions[, "1"]
    
    # Outcome: ranger
    out_dat <- data.frame(Y = Y, treat = A, X)
    out_mod <- ranger(Y ~ ., data = out_dat, num.trees = 500, min.node.size = 5)
    dat1 <- data.frame(Y = Y, treat = 1, X)
    dat0 <- data.frame(Y = Y, treat = 0, X)
    mu1  <- predict(out_mod, data = dat1)$predictions
    mu0  <- predict(out_mod, data = dat0)$predictions
    
  } else if (spec == "outcome_wrong") {
    
    # PS: ranger probability (correct)
    ps_mod <- ranger(
      dependent.variable.name = "treat",
      data = data.frame(treat = factor(A), X),
      probability = TRUE,
      num.trees = 500,
      min.node.size = 5
    )
    
    ps <- predict(
      ps_mod,
      data = data.frame(treat = factor(A), X)
    )$predictions[, "1"]
    
    # Outcome: linear regression (wrong)
    age_col <- grep("^AGE23X", colnames(X), value = TRUE)[1]
    sex_col <- grep("^SEX",    colnames(X), value = TRUE)[1]
    
    out_df <- data.frame(
      Y = Y,
      treat = A,
      age = X[, age_col],
      sex = X[, sex_col]
    )
    
    out_mod <- lm(Y ~ ., data = out_df)
    
    df1 <- data.frame(
      Y = Y,
      treat = 1,
      age = X[, age_col],
      sex = X[, sex_col]
    )
    
    df0 <- data.frame(
      Y = Y,
      treat = 0,
      age = X[, age_col],
      sex = X[, sex_col]
    )
    
    mu1 <- predict(out_mod, newdata = df1)
    mu0 <- predict(out_mod, newdata = df0)
  }  else if (spec == "ps_wrong") {
    # PS: logistic, 나이+성별만
    age_col <- grep("^AGE23X", colnames(X), value = TRUE)[1]
    sex_col <- grep("^SEX",    colnames(X), value = TRUE)[1]
    ps_df   <- data.frame(A = A, age = X[, age_col], sex = X[, sex_col])
    ps_mod  <- glm(A ~ age + sex, data = ps_df, family = binomial())
    ps      <- predict(ps_mod, type = "response")
    
    # Outcome: ranger (correct)
    out_dat <- data.frame(Y = Y, treat = A, X)
    out_mod <- ranger(Y ~ ., data = out_dat, num.trees = 500, min.node.size = 5)
    dat1 <- data.frame(Y = Y, treat = 1, X)
    dat0 <- data.frame(Y = Y, treat = 0, X)
    mu1  <- predict(out_mod, data = dat1)$predictions
    mu0  <- predict(out_mod, data = dat0)$predictions
    
  } else if (spec == "both_wrong") {
    # PS: logistic, 나이+성별만
    age_col <- grep("^AGE23X", colnames(X), value = TRUE)[1]
    sex_col <- grep("^SEX",    colnames(X), value = TRUE)[1]
    ps_df   <- data.frame(A = A, age = X[, age_col], sex = X[, sex_col])
    ps_mod  <- glm(A ~ age + sex, data = ps_df, family = binomial())
    ps      <- predict(ps_mod, type = "response")
    
    # Outcome: linear regression (wrong)
    out_df  <- data.frame(Y = Y, treat = A, age = X[, age_col], sex = X[, sex_col])
    out_mod <- lm(Y ~ ., data = out_df)
    df1     <- data.frame(Y = Y, treat = 1, age = X[, age_col], sex = X[, sex_col])
    df0     <- data.frame(Y = Y, treat = 0, age = X[, age_col], sex = X[, sex_col])
    mu1     <- predict(out_mod, newdata = df1)
    mu0     <- predict(out_mod, newdata = df0)
    
  } else {
    stop("Unknown spec: ", spec)
  }
  
  # PS clipping (0.01 고정)
  ps <- pmax(pmin(ps, 0.99), 0.01)
  list(ps = ps, mu1 = mu1, mu0 = mu0)
}


# ── 7. 공통 헬퍼 ─────────────────────────────────────────────────────────────

fmt_result <- function(method, spec, est, se, extra = list()) {
  df <- data.frame(
    spec     = spec,
    method   = method,
    estimate = est,
    se       = se,
    ci_lower = est - 1.96 * se,
    ci_upper = est + 1.96 * se,
    stringsAsFactors = FALSE
  )
  for (nm in names(extra)) df[[nm]] <- extra[[nm]]
  df
}

tmle_to_df <- function(label, spec, res) {
  est <- res$estimate %||% NA_real_
  se  <- res$se       %||% NA_real_
  data.frame(
    spec           = spec,
    method         = label,
    estimate       = est,
    se             = se,
    ci_lower       = if (!is.null(res$ci_lower)) res$ci_lower
    else if (!is.na(est) && !is.na(se)) est - 1.96*se
    else NA_real_,
    ci_upper       = if (!is.null(res$ci_upper)) res$ci_upper
    else if (!is.na(est) && !is.na(se)) est + 1.96*se
    else NA_real_,
    clip           = res$clip           %||% NA_real_,
    ess_ratio      = res$ess_ratio      %||% NA_real_,
    ess_after_clip = res$ess_after_clip %||% NA_real_,
    stringsAsFactors = FALSE
  )
}

safe_run <- function(label, spec, expr) {
  cat(sprintf("  [%s | %s] ", spec, label))
  tryCatch({
    res <- expr
    cat(sprintf("estimate = %.4f\n",
                if (!is.null(res$estimate)) res$estimate else res$estimate[[1]]))
    res
  }, error = function(e) {
    cat(sprintf("오류: %s\n", conditionMessage(e)))
    data.frame(spec=spec, method=label,
               estimate=NA_real_, se=NA_real_,
               ci_lower=NA_real_, ci_upper=NA_real_,
               clip=NA_real_, ess_ratio=NA_real_, ess_after_clip=NA_real_,
               stringsAsFactors=FALSE)
  })
}


# ── 8. 시나리오 순회 실행 ─────────────────────────────────────────────────────
SPECS <- c("both_correct", "ps_wrong", "both_wrong")

all_results <- list()

for (spec in SPECS) {
  
  cat(sprintf("\n========== 시나리오: %s ==========\n", spec))
  
  res_list <- list()
  
  # ── 8-1. IPW ──────────────────────────────────────────────────────────────
  nuis <- fit_nuisance_for_ipw_aipw(spec)
  Y_vec <- dat_small$Y
  A_vec <- dat_small$treat
  
  res_list[["IPW"]] <- safe_run("IPW", spec, {
    ps_c <- pmax(pmin(nuis$ps, 0.99), 0.01)
    w1   <- A_vec     / ps_c
    w0   <- (1-A_vec) / (1-ps_c)
    mu1_h <- sum(A_vec*Y_vec*w1)     / sum(A_vec*w1)
    mu0_h <- sum((1-A_vec)*Y_vec*w0) / sum((1-A_vec)*w0)
    est   <- mu1_h - mu0_h
    eif   <- A_vec*w1*(Y_vec-mu1_h)/mean(A_vec*w1) -
      (1-A_vec)*w0*(Y_vec-mu0_h)/mean((1-A_vec)*w0)
    se    <- sqrt(var(eif)/length(Y_vec))
    w_all <- ifelse(A_vec==1, w1, w0)
    ess_r <- (sum(w_all)^2/sum(w_all^2)) / length(Y_vec)
    fmt_result("IPW", spec, est, se,
               list(clip=0.01, ess_ratio=round(ess_r,3), ess_after_clip=NA_real_))
  })
  
  # ── 8-2. AIPW ─────────────────────────────────────────────────────────────
  res_list[["AIPW"]] <- safe_run("AIPW", spec, {
    ps_c <- pmax(pmin(nuis$ps, 0.99), 0.01)
    eif  <- (A_vec/ps_c)*(Y_vec - nuis$mu1) -
      ((1-A_vec)/(1-ps_c))*(Y_vec - nuis$mu0) +
      (nuis$mu1 - nuis$mu0)
    est  <- mean(eif)
    se   <- sqrt(var(eif)/length(Y_vec))
    fmt_result("AIPW", spec, est, se,
               list(clip=0.01, ess_ratio=NA_real_, ess_after_clip=NA_real_))
  })
  
  # ── 8-3. DML ──────────────────────────────────────────────────────────────
  learners <- make_dml_learners(spec)
  
  res_list[["DML"]] <- safe_run("DML", spec, {
    covcols  <- setdiff(names(dat_dml), c("Y","treat"))
    dml_data <- DoubleMLData$new(as.data.table(dat_dml),
                                 y_col="Y", d_cols="treat", x_cols=covcols)
    obj <- DoubleMLIRM$new(
      data               = dml_data,
      ml_g               = learners$ml_g$clone(),
      ml_m               = learners$ml_m$clone(),
      n_folds            = 5,
      score              = "ATE",
      trimming_rule      = "truncate",
      trimming_threshold = 0.01
    )
    obj$fit()
    est <- as.numeric(obj$coef["treat"])
    se  <- as.numeric(obj$se["treat"])
    fmt_result("DML", spec, est, se,
               list(clip=0.01, ess_ratio=NA_real_, ess_after_clip=NA_real_))
  })
  
  # ── 8-4. DML* (self_normalize) ────────────────────────────────────────────
  res_list[["DML_star"]] <- safe_run("DML_star", spec, {
    covcols  <- setdiff(names(dat_dml), c("Y","treat"))
    dml_data <- DoubleMLData$new(as.data.table(dat_dml),
                                 y_col="Y", d_cols="treat", x_cols=covcols)
    obj <- DoubleMLIRM$new(
      data               = dml_data,
      ml_g               = learners$ml_g$clone(),
      ml_m               = learners$ml_m$clone(),
      n_folds            = 5,
      score              = "ATE",
      trimming_rule      = "self_normalize",
      trimming_threshold = 0.01
    )
    obj$fit()
    est <- as.numeric(obj$coef["treat"])
    se  <- as.numeric(obj$se["treat"])
    fmt_result("DML_star", spec, est, se,
               list(clip=0.01, ess_ratio=NA_real_, ess_after_clip=NA_real_))
  })
  
  # ── 8-5. TMLE_fixed ───────────────────────────────────────────────────────
  res_list[["TMLE_fixed"]] <- safe_run("TMLE_fixed", spec, {
    res <- fit_one_tmle(
      dat        = dat_tmle,
      spec       = spec,
      clip       = 0.01,
      resolve_fn = resolve_spec
    )
    tmle_to_df("TMLE_fixed", spec, res)
  })
  
  # ── 8-6. TMLE_n_only ──────────────────────────────────────────────────────
  res_list[["TMLE_n_only"]] <- safe_run("TMLE_n_only", spec, {
    res <- fit_one_tmle_n_only(
      dat        = dat_tmle,
      spec       = spec,
      resolve_fn = resolve_spec
    )
    tmle_to_df("TMLE_n_only", spec, res)
  })
  
  # ── 8-7. TMLE_ESS_n (adaptive) ────────────────────────────────────────────
  res_list[["TMLE_ESS_n"]] <- safe_run("TMLE_ESS_n", spec, {
    res <- fit_one_tmle_adaptive(
      dat        = dat_tmle,
      spec       = spec,
      resolve_fn = resolve_spec
    )
    tmle_to_df("TMLE_ESS_n", spec, res)
  })
  
  # ── 8-8. TMLE4_ESS_constrained ────────────────────────────────────────────
  res_list[["TMLE4_ESS_constrained"]] <- safe_run("TMLE4_ESS_constrained", spec, {
    res <- fit_one_tmle_ess_constrained(
      dat        = dat_tmle,
      spec       = spec,
      resolve_fn = resolve_spec
    )
    tmle_to_df("TMLE4_ESS_constrained", spec, res)
  })
  
  # 시나리오 결과 저장
  all_results[[spec]] <- res_list
}


# ── 9. 결과 정리 ─────────────────────────────────────────────────────────────
cat("\n=== 전체 결과 취합 ===\n")

core_cols <- c("spec","method","estimate","se","ci_lower","ci_upper",
               "clip","ess_ratio","ess_after_clip")

final_results <- purrr::map_dfr(SPECS, function(sp) {
  purrr::map_dfr(names(all_results[[sp]]), function(m) {
    res <- all_results[[sp]][[m]]
    for (col in core_cols) if (!(col %in% names(res))) res[[col]] <- NA_real_
    res[, core_cols]
  })
})

# spec 순서 고정
method_order <- c("IPW","AIPW","DML","DML_star",
                  "TMLE_fixed","TMLE_n_only","TMLE_ESS_n","TMLE4_ESS_constrained")
spec_order   <- c("both_correct","ps_wrong","both_wrong")
spec_labels  <- c(
  both_correct = "Both Correct",
  ps_wrong     = "PS Wrong",
  both_wrong   = "Both Wrong"
)

final_results <- final_results %>%
  mutate(
    method = factor(method, levels = method_order),
    spec   = factor(spec,   levels = spec_order,
                    labels = spec_labels[spec_order])
  )

cat("\n========== 최종 결과 ==========\n")
print(final_results %>% select(spec, method, estimate, se, ci_lower, ci_upper),
      digits=4, row.names=FALSE)


# ── 10. 시각화 ────────────────────────────────────────────────────────────────
p <- ggplot(
  final_results %>% filter(!is.na(estimate)),
  aes(x = method, y = estimate,
      ymin = ci_lower, ymax = ci_upper,
      color = method, shape = method)
) +
  geom_point(size = 3) +
  geom_errorbar(width = 0.3, linewidth = 0.8) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  facet_wrap(~ spec, ncol = 3) +
  labs(
    title    = "인과추론 방법론 × 모델사양별 ATE 추정 비교",
    subtitle = "보험가입(INSCOV23) → 총 의료비 log(TOTEXP23+1) | MEPS 2023",
    x        = NULL,
    y        = "추정 ATE (95% CI)"
  ) +
  theme_bw(base_size = 12) +
  theme(
    legend.position  = "bottom",
    legend.title     = element_blank(),
    axis.text.x      = element_blank(),
    axis.ticks.x     = element_blank(),
    strip.text       = element_text(face = "bold", size = 11),
    plot.title       = element_text(face = "bold")
  )

print(p)
ggsave(
  "/Users/sunnusnutt/Desktop/26-1/한국통계학회/final_code/MEPS_ATE_by_spec.png",
  p, width = 13, height = 6, dpi = 150
)

# ── 10-2. 방법론별 시각화 (시나리오를 색상으로) ──────────────────────────────
p2 <- ggplot(
  final_results %>% filter(!is.na(estimate)),
  aes(x = spec, y = estimate,
      ymin = ci_lower, ymax = ci_upper,
      color = spec)
) +
  geom_point(size = 3) +
  geom_errorbar(width = 0.3, linewidth = 0.8) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  facet_wrap(~ method, ncol = 4) +
  labs(
    title    = "모델사양 × 방법론별 ATE 추정 비교",
    subtitle = "보험가입(INSCOV23) → 총 의료비 log(TOTEXP23+1) | MEPS 2023",
    x        = NULL,
    y        = "추정 ATE (95% CI)",
    color    = "시나리오"
  ) +
  theme_bw(base_size = 12) +
  theme(
    legend.position  = "bottom",
    axis.text.x      = element_blank(),
    axis.ticks.x     = element_blank(),
    strip.text       = element_text(face = "bold", size = 10),
    plot.title       = element_text(face = "bold")
  )

print(p2)
ggsave(
  "/Users/sunnusnutt/Desktop/26-1/한국통계학회/final_code/MEPS_ATE_by_method.png",
  p2, width = 14, height = 8, dpi = 150
)


# ── 11. 엑셀 저장 ─────────────────────────────────────────────────────────────
wb <- createWorkbook()

for (sp in levels(final_results$spec)) {
  df_sp <- final_results %>%
    filter(spec == sp) %>%
    arrange(method)
  addWorksheet(wb, sheetName = sp)
  writeData(wb, sheet = sp, x = df_sp)
}

addWorksheet(wb, sheetName = "ALL")
writeData(wb, sheet = "ALL", x = final_results %>% arrange(spec, method))

saveWorkbook(
  wb,
  file      = "/Users/sunnusnutt/Desktop/26-1/한국통계학회/final_code/MEPS_DR_results_by_spec.xlsx",
  overwrite = TRUE
)

cat("\n완료:\n")
cat("  MEPS_ATE_by_spec.png\n")
cat("  MEPS_ATE_by_method.png\n")
cat("  MEPS_DR_results_by_spec.xlsx\n")
