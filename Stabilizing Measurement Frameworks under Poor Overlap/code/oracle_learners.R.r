# ============================================================
# oracle_learners.R
#
# DML(DoubleML)에서 oracle nuisance learner를 사용하기 위한
# mlr3 custom learner 정의 파일.
#
# Naming convention:
#   g{model}_correct_oracle : outcome regression learner
#   m{model}_correct_oracle : propensity score learner
#
# 여기서는 사용자가 요청한 표기법을 따른다.
#   g = outcome regression E[Y | A, X]
#   m = propensity score P[A = 1 | X]
#
# 사용법:
#   source("oracle_learners.R")
#   ml_g <- lrn_g2_correct_oracle()
#   ml_m <- lrn_m2_correct_oracle()
#
# 중요:
#   DoubleMLIRM은 outcome learner g를 A=0/A=1 group별로 따로 학습하므로
#   DML용 g learner formula에는 treat를 직접 넣지 않는다.
#   반면 propensity learner m은 treat를 target으로 두고 P(A=1|X)를 학습한다.
# ============================================================

library(R6)
library(mlr3)

# ------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------

.as_binary_numeric <- function(x) {
  if (is.factor(x)) {
    return(as.integer(as.character(x)))
  }
  as.integer(x)
}

.make_classif_prediction <- function(p1, task) {
  p1 <- as.numeric(p1)
  p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)

  lvls <- task$class_names
  if (is.null(lvls) || length(lvls) == 0) lvls <- c("0", "1")

  # DoubleML binary treatment에서는 보통 class name이 "0", "1"이다.
  pos_class <- if ("1" %in% lvls) "1" else lvls[length(lvls)]
  neg_class <- setdiff(lvls, pos_class)[1]
  if (is.na(neg_class)) neg_class <- lvls[1]

  prob <- matrix(NA_real_, nrow = length(p1), ncol = length(lvls),
                 dimnames = list(NULL, lvls))
  prob[, pos_class] <- p1
  if (length(lvls) == 2) {
    prob[, neg_class] <- 1 - p1
  } else {
    # binary가 아닌 비정상 상황 방어용: 남은 class에 균등 분배
    other <- setdiff(lvls, pos_class)
    prob[, other] <- (1 - p1) / length(other)
  }

  response <- factor(ifelse(p1 >= 0.5, pos_class, neg_class), levels = lvls)
  list(response = response, prob = prob)
}

.safe_glm_binomial <- function(formula, data) {
  # cross-fitting fold 안에서 treatment가 한 class만 남는 예외 방어
  y_name <- all.vars(formula)[1]
  y <- .as_binary_numeric(data[[y_name]])

  if (length(unique(y)) < 2) {
    return(list(type = "constant", p = mean(y)))
  }

  data[[y_name]] <- y
  list(type = "glm", fit = glm(formula, data = data, family = binomial()))
}

.predict_safe_glm_binomial <- function(model, newdata) {
  if (is.list(model) && identical(model$type, "constant")) {
    return(rep(model$p, nrow(newdata)))
  }
  if (is.list(model) && identical(model$type, "glm")) {
    return(as.numeric(predict(model$fit, newdata = newdata, type = "response")))
  }
  as.numeric(predict(model, newdata = newdata, type = "response"))
}

# ============================================================
# 1) Outcome oracle learners: g1 ~ g4
# ============================================================

# M1 Linear DGP
#   Y = 2A + 1.5X1 + 0.8X2 + eps
# DoubleMLIRM fits g separately by treatment group, so use X only.
LearnerRegrG1CorrectOracle <- R6Class(
  "LearnerRegrG1CorrectOracle",
  inherit = LearnerRegr,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "g1_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = "response",
        packages      = "stats",
        label         = "Oracle outcome learner for M1 linear DGP"
      )
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      lm(y ~ x1 + x2, data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      response <- as.numeric(predict(self$model, newdata = newdata))
      list(response = response)
    }
  )
)

# M2 Nonlinear DGP
#   Y = 3A + 2*plogis(X1) + sin(X2) + eps
LearnerRegrG2CorrectOracle <- R6Class(
  "LearnerRegrG2CorrectOracle",
  inherit = LearnerRegr,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "g2_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = "response",
        packages      = "stats",
        label         = "Oracle outcome learner for M2 nonlinear DGP"
      )
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      lm(y ~ I(plogis(x1)) + I(sin(x2)), data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      response <- as.numeric(predict(self$model, newdata = newdata))
      list(response = response)
    }
  )
)

# M3 Bounded DGP
#   mu_a = plogis(-0.3 + a + 0.8sin(X1) + 0.6cos(X2) + 0.4X1X2)
# DoubleMLIRM fits g separately by treatment group, so treatment shift is absorbed by group-specific intercept.
LearnerRegrG3CorrectOracle <- R6Class(
  "LearnerRegrG3CorrectOracle",
  inherit = LearnerRegr,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "g3_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = "response",
        packages      = "stats",
        label         = "Oracle outcome learner for M3 bounded DGP"
      )
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      lm(y ~ I(sin(x1)) + I(cos(x2)) + I(x1 * x2), data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      response <- as.numeric(predict(self$model, newdata = newdata))
      response <- pmin(pmax(response, 0), 1)
      list(response = response)
    }
  )
)

# M4 High-dimensional DGP
#   mu0 = sin(X1) + 0.5X2^2 - 0.6X3 + 0.5X6X7 + 0.3|X8|
#   Y   = 2A + mu0 + eps
LearnerRegrG4CorrectOracle <- R6Class(
  "LearnerRegrG4CorrectOracle",
  inherit = LearnerRegr,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "g4_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = "response",
        packages      = "stats",
        label         = "Oracle outcome learner for M4 high-dimensional DGP"
      )
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      lm(y ~ I(sin(x1)) + I(x2^2) + x3 + I(x6 * x7) + I(abs(x8)),
         data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      response <- as.numeric(predict(self$model, newdata = newdata))
      list(response = response)
    }
  )
)

# ============================================================
# 2) Propensity oracle learners: m1 ~ m4
# ============================================================
# 핵심 수정:
#   m learner는 반드시 LearnerClassif 기반이어야 하고,
#   twoclass task를 지원한다고 properties = "twoclass"를 명시해야 한다.
#   이걸 빼면 다음 오류가 난다:
#   Task 'nuis_m' has property 'twoclass', but learner 'm*_correct_oracle' does not support that.

# M1 Linear PS
#   default/mild/severe all use x1, x2 with different coefficients.
LearnerClassifM1CorrectOracle <- R6Class(
  "LearnerClassifM1CorrectOracle",
  inherit = LearnerClassif,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "m1_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = c("response", "prob"),
        properties    = "twoclass",
        packages      = "stats",
        label         = "Oracle propensity learner for M1 linear DGP"
      )
      self$predict_type <- "prob"
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      .safe_glm_binomial(treat ~ x1 + x2, data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      p1 <- .predict_safe_glm_binomial(self$model, newdata)
      .make_classif_prediction(p1, task)
    }
  )
)

# M2 Nonlinear PS
#   p = plogis(c1 * sin(X1) + c2 * X2)
#   default/mild/severe have different coefficients but same sufficient terms.
LearnerClassifM2CorrectOracle <- R6Class(
  "LearnerClassifM2CorrectOracle",
  inherit = LearnerClassif,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "m2_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = c("response", "prob"),
        properties    = "twoclass",
        packages      = "stats",
        label         = "Oracle propensity learner for M2 nonlinear DGP"
      )
      self$predict_type <- "prob"
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      .safe_glm_binomial(treat ~ I(sin(x1)) + x2, data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      p1 <- .predict_safe_glm_binomial(self$model, newdata)
      .make_classif_prediction(p1, task)
    }
  )
)

# M3 Bounded PS
#   p = plogis(c1 * sin(X1) + c2 * X2)
#   outcome is bounded, but treatment assignment follows the same nonlinear PS form as M2.
LearnerClassifM3CorrectOracle <- R6Class(
  "LearnerClassifM3CorrectOracle",
  inherit = LearnerClassif,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "m3_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = c("response", "prob"),
        properties    = "twoclass",
        packages      = "stats",
        label         = "Oracle propensity learner for M3 bounded DGP"
      )
      self$predict_type <- "prob"
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      .safe_glm_binomial(treat ~ I(sin(x1)) + x2, data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      p1 <- .predict_safe_glm_binomial(self$model, newdata)
      .make_classif_prediction(p1, task)
    }
  )
)

# M4 High-dimensional PS
#   default: p = plogis(0.5*x1 - 0.5*x2 + 0.3*x3)
#   mild   : p = plogis(1.0*x1 - 1.0*x2 + 0.5*x3)
#   severe : p = plogis(2.0*x1 + 1.5*x2 - 1.0*x5)
#   x1, x2, x3, x5를 포함하면 모든 scenario를 cover하는 correctly specified model이다.
LearnerClassifM4CorrectOracle <- R6Class(
  "LearnerClassifM4CorrectOracle",
  inherit = LearnerClassif,
  public = list(
    initialize = function() {
      super$initialize(
        id            = "m4_correct_oracle",
        feature_types = c("integer", "numeric"),
        predict_types = c("response", "prob"),
        properties    = "twoclass",
        packages      = "stats",
        label         = "Oracle propensity learner for M4 high-dimensional DGP"
      )
      self$predict_type <- "prob"
    }
  ),
  private = list(
    .train = function(task) {
      dat <- task$data()
      .safe_glm_binomial(treat ~ x1 + x2 + x3 + x5, data = dat)
    },
    .predict = function(task) {
      newdata <- task$data()
      p1 <- .predict_safe_glm_binomial(self$model, newdata)
      .make_classif_prediction(p1, task)
    }
  )
)

# ============================================================
# 3) Helper constructors
# ============================================================

lrn_g1_correct_oracle <- function() LearnerRegrG1CorrectOracle$new()
lrn_g2_correct_oracle <- function() LearnerRegrG2CorrectOracle$new()
lrn_g3_correct_oracle <- function() LearnerRegrG3CorrectOracle$new()
lrn_g4_correct_oracle <- function() LearnerRegrG4CorrectOracle$new()

lrn_m1_correct_oracle <- function() LearnerClassifM1CorrectOracle$new()
lrn_m2_correct_oracle <- function() LearnerClassifM2CorrectOracle$new()
lrn_m3_correct_oracle <- function() LearnerClassifM3CorrectOracle$new()
lrn_m4_correct_oracle <- function() LearnerClassifM4CorrectOracle$new()

# Backward-compatible aliases for older scripts
lrn_oracle_linear    <- lrn_g1_correct_oracle
lrn_oracle_nonlinear <- lrn_g2_correct_oracle
lrn_oracle_bounded   <- lrn_g3_correct_oracle
lrn_oracle_highdim   <- lrn_g4_correct_oracle

# Optional mlr3 dictionary registration so lrn("g2_correct_oracle") also works.
# If an id already exists, keep the existing entry to avoid re-source errors.
register_oracle_learners <- function() {
  entries <- list(
    g1_correct_oracle = LearnerRegrG1CorrectOracle,
    g2_correct_oracle = LearnerRegrG2CorrectOracle,
    g3_correct_oracle = LearnerRegrG3CorrectOracle,
    g4_correct_oracle = LearnerRegrG4CorrectOracle,
    m1_correct_oracle = LearnerClassifM1CorrectOracle,
    m2_correct_oracle = LearnerClassifM2CorrectOracle,
    m3_correct_oracle = LearnerClassifM3CorrectOracle,
    m4_correct_oracle = LearnerClassifM4CorrectOracle
  )

  for (id in names(entries)) {
    if (!(id %in% mlr_learners$keys())) {
      mlr_learners$add(id, entries[[id]])
    }
  }
  invisible(TRUE)
}

tryCatch(register_oracle_learners(), error = function(e) invisible(FALSE))
