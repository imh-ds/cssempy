# ==============================================================================
# Export golden R fixtures for cssempy parity tests
# Purpose: Generate deterministic reference outputs from the pinned R cssem
#          package so the Python port can verify numerical and API parity.
# Input:   Simulated survey data created deterministically inside this script.
# Output:  tests/fixtures/*.json
# Run from: the cssempy repository root with R 4.6.0
# ==============================================================================

# ---- Setup ----
# Load every package at the top so missing dependencies fail immediately.
suppressPackageStartupMessages({
  library(cssem)
  library(jsonlite)
  library(splines)
  library(MASS)
})

# Keep all outputs inside the repository using a relative path.
out_dir <- "tests/fixtures"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Fixed baseline metadata recorded alongside the exported fixtures so every
# parity test can confirm which R package version produced its reference.
baseline_sha <- "8e44457"
seed_base <- 20270101L
digits_out <- 12L
em_iters <- 200L # Doubled internally to a 400-step EM cap so reference fits converge.
em_tol <- 1e-4

# ---- Helpers ----
#' Extract a compact summary of a fit_states object for cross-language checks.
#'
#' @param fit A fitted `fit_states` object.
#' @return A named list holding scores, reliability, encoders, and accounting.
summarize_fit <- function(fit) {
  encoders <- lapply(fit$full_encoders, function(construct_enc) {
    if (is.null(construct_enc)) return(NULL)
    if (identical(construct_enc$type, "manifest")) {
      return(list(
        type = "manifest",
        indicator = construct_enc$indicators,
        key = construct_enc$key,
        standardize = isTRUE(construct_enc$standardize),
        center = unname(construct_enc$center),
        scale = unname(construct_enc$scale)
      ))
    }
    items <- lapply(construct_enc$encoders, function(enc) {
      if (identical(enc$type, "ordinal")) {
        list(
          type = "ordinal",
          a = unname(enc$a),
          tau = unname(as.numeric(enc$tau)),
          k = as.integer(enc$k)
        )
      } else {
        list(
          type = "continuous",
          intercept = unname(enc$intercept),
          slope = unname(enc$slope),
          sigma = unname(enc$sigma)
        )
      }
    })
    names(items) <- construct_enc$indicators
    list(
      type = construct_enc$estimator,
      converged = isTRUE(construct_enc$converged),
      iterations = as.integer(construct_enc$iterations),
      items = items,
      levels = setNames(construct_enc$levels, construct_enc$indicators)
    )
  })
  acct <- sample_accounting(fit)
  list(
    scores = as.list(fit$locked_scores),
    reliability = as.list(fit$reliability),
    encoders = encoders,
    sample_accounting = list(
      input_n = acct$input_n,
      retained_n = acct$retained_n,
      excluded_n = acct$excluded_n,
      partial_rows = acct$partial_rows,
      prior_only_rows = acct$prior_only_rows
    ),
    measurement_engine = as.list(fit$measurement_engine)
  )
}

#' Extract key numeric tables from a cssem_association object.
#'
#' @param assoc A fitted `cssem_association` object.
#' @return A named list with effect ledger, corrected effects, and params.
summarize_association <- function(assoc) {
  list(
    effect_ledger = as.list(effect_ledger(assoc)),
    parameter_table = as.list(parameter_table(assoc)),
    corrected_effects = lapply(assoc$corrected_effects, as.list),
    equation_population = as.list(assoc$equation_population)
  )
}

# ---- Fixture 1: Ordinal measurement and linear association ----
# Explicit folds remove R-vs-Python RNG differences from fold assignment,
# letting Phase 1 and Phase 2 compare exact EM and structural outputs.
set.seed(seed_base)
ord_data <- simulate_states(n = 150, seed = 1L)
ord_folds <- rep(1:3, length.out = nrow(ord_data))

ord_model <- specify_measurement(
  A = ordinal("a1", "a2", "a3", "a4"),
  B = ordinal("b1", "b2", "b3", "b4"),
  folds = 3L
)
ord_fit <- fit_states(
  ord_model,
  ord_data,
  seed = 1L,
  iterations = em_iters,
  tolerance = em_tol,
  split = ord_folds,
  diagnostics = TRUE
)
ord_struct <- specify_structure(B ~ linear(A), order = c("A", "B"))
ord_assoc <- associate(
  ord_fit,
  ord_struct,
  folds = ord_folds,
  structural_repeats = 1L,
  eiv_bootstrap = 0L,
  seed = 2L
)

ord_payload <- list(
  data = as.list(ord_data),
  folds = as.integer(ord_folds),
  fit = summarize_fit(ord_fit),
  association = summarize_association(ord_assoc)
)
write_json(
  ord_payload,
  file.path(out_dir, "ordinal_basic.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 2: Mixed items, reverse key, and missing-data policies ----
# Exercise ordinal + continuous items inside one construct, a manifest
# covariate, partial item missingness, an all-items-missing row (prior_only),
# and a missing manifest cell so available-case structural fitting is covered.
set.seed(seed_base + 1L)
mix_data <- simulate_states(n = 160, seed = 11L)
mix_data$a2 <- 6L - mix_data$a2 # Reverse-keyed indicator to verify keys = -1.
a1_z <- as.numeric(scale(mix_data$a1))
a1_z[!is.finite(a1_z)] <- 0
mix_data$a_cont <- 0.8 * a1_z + rnorm(nrow(mix_data), sd = 0.6)
mix_data$cov_x <- rnorm(nrow(mix_data))

# Inject deterministic missing patterns covering partial, prior_only, manifest.
mix_data$a1[c(1, 5, 10)] <- NA
mix_data$a2[c(2, 5)] <- NA
mix_data[15, c("a1", "a2", "a3", "a4", "a_cont")] <- NA
mix_data$cov_x[c(3, 20)] <- NA
mix_folds <- rep(1:4, length.out = nrow(mix_data))

mix_model <- specify_measurement(
  A = mixed_items(
    ordinal("a1", "a2", "a3", "a4", keys = c(1, -1, 1, 1)),
    continuous("a_cont")
  ),
  B = ordinal("b1", "b2", "b3", "b4"),
  X = manifest("cov_x"),
  folds = 4L
)
mix_fit <- fit_states(
  mix_model,
  mix_data,
  seed = 12L,
  iterations = em_iters,
  tolerance = em_tol,
  split = mix_folds,
  missing_policy = "partial",
  diagnostics = FALSE
)
mix_struct <- specify_structure(
  B ~ linear(A) + linear(X),
  order = c("X", "A", "B")
)
mix_assoc <- associate(
  mix_fit,
  mix_struct,
  folds = mix_folds,
  structural_repeats = 1L,
  missing_policy = "available",
  seed = 13L
)

mix_payload <- list(
  data = as.list(mix_data),
  folds = as.integer(mix_folds),
  fit = summarize_fit(mix_fit),
  association = summarize_association(mix_assoc)
)
write_json(
  mix_payload,
  file.path(out_dir, "mixed_missing.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 3: Interaction EIV coding invariance ----
# Verify the PR #16 fix: recoding a binary moderator W from 0/1 to -1/1 must
# leave the corrected interaction coefficient unchanged when main effects stay.
set.seed(seed_base + 2L)
n_int <- 300L
x_lat <- rnorm(n_int)
w_bin <- rbinom(n_int, 1L, 0.5)
y_int <- 0.5 * x_lat + 0.3 * w_bin + 0.4 * x_lat * w_bin + rnorm(n_int, sd = 0.8)
int_data <- data.frame(
  x1 = x_lat + rnorm(n_int, sd = 0.6),
  x2 = x_lat + rnorm(n_int, sd = 0.6),
  x3 = x_lat + rnorm(n_int, sd = 0.6),
  x4 = x_lat + rnorm(n_int, sd = 0.6),
  y1 = y_int + rnorm(n_int, sd = 0.5),
  y2 = y_int + rnorm(n_int, sd = 0.5),
  y3 = y_int + rnorm(n_int, sd = 0.5),
  y4 = y_int + rnorm(n_int, sd = 0.5),
  w01 = w_bin,
  w_pm = 2L * w_bin - 1L
)
int_folds <- rep(1:3, length.out = n_int)

fit_int_01 <- fit_states(
  specify_measurement(
    X = continuous("x1", "x2", "x3", "x4"),
    Y = continuous("y1", "y2", "y3", "y4"),
    W = manifest("w01", standardize = FALSE),
    folds = 3L
  ),
  int_data,
  seed = 21L,
  iterations = em_iters,
  tolerance = em_tol,
  split = int_folds,
  diagnostics = FALSE
)
fit_int_pm <- fit_states(
  specify_measurement(
    X = continuous("x1", "x2", "x3", "x4"),
    Y = continuous("y1", "y2", "y3", "y4"),
    W = manifest("w_pm", standardize = FALSE),
    folds = 3L
  ),
  int_data,
  seed = 21L,
  iterations = em_iters,
  tolerance = em_tol,
  split = int_folds,
  diagnostics = FALSE
)
int_struct <- specify_structure(
  Y ~ linear(X) + linear(W) + X:W,
  order = c("X", "W", "Y")
)
assoc_int_01 <- associate(fit_int_01, int_struct, folds = int_folds, structural_repeats = 1L, seed = 22L)
assoc_int_pm <- associate(fit_int_pm, int_struct, folds = int_folds, structural_repeats = 1L, seed = 22L)

int_payload <- list(
  data = as.list(int_data),
  folds = as.integer(int_folds),
  coding_01 = summarize_association(assoc_int_01),
  coding_pm = summarize_association(assoc_int_pm),
  fit_01 = summarize_fit(fit_int_01)
)
write_json(
  int_payload,
  file.path(out_dir, "interactions_eiv.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 4: Binary and ordinal logit outcomes ----
# Both main-effect and interaction models are exported so Phase 2 can test
# binomial glm, proportional-odds polr, Wald z p-values, and marginal contrasts.
# Missing item cells are replaced with 0 only when simulating the outcome.
set.seed(seed_base + 3L)
cat_data <- simulate_states(n = 240, seed = 31L)
a_z <- as.numeric(scale(rowMeans(cat_data[paste0("a", 1:4)], na.rm = TRUE)))
b_z <- as.numeric(scale(rowMeans(cat_data[paste0("b", 1:4)], na.rm = TRUE)))
a_z[!is.finite(a_z)] <- 0
b_z[!is.finite(b_z)] <- 0
cat_data$bin_y <- rbinom(nrow(cat_data), 1L, plogis(0.7 * a_z + 0.4 * b_z + 0.3 * a_z * b_z))
eta_ord <- 0.8 * a_z + 0.35 * b_z
cat_data$ord_y <- cut(
  eta_ord + rlogis(nrow(cat_data)),
  breaks = c(-Inf, -0.7, 0.2, 1.1, Inf),
  labels = FALSE
)
cat_folds <- rep(1:3, length.out = nrow(cat_data))

cat_model <- specify_measurement(
  A = ordinal("a1", "a2", "a3", "a4"),
  B = ordinal("b1", "b2", "b3", "b4"),
  BinY = manifest("bin_y", standardize = FALSE),
  OrdY = manifest("ord_y", standardize = FALSE),
  folds = 3L
)
cat_fit <- fit_states(
  cat_model,
  cat_data,
  seed = 32L,
  iterations = em_iters,
  tolerance = em_tol,
  split = cat_folds,
  diagnostics = FALSE
)
bin_struct <- specify_structure(
  BinY ~ linear(A) + linear(B) + A:B,
  order = c("A", "B", "BinY", "OrdY"),
  families = list(BinY = binary_outcome())
)
ord_cat_struct <- specify_structure(
  OrdY ~ linear(A) + linear(B),
  order = c("A", "B", "BinY", "OrdY"),
  families = list(OrdY = ordinal_outcome())
)
bin_assoc <- associate(cat_fit, bin_struct, folds = cat_folds, structural_repeats = 1L, seed = 33L)
ord_cat_assoc <- associate(cat_fit, ord_cat_struct, folds = cat_folds, structural_repeats = 1L, seed = 34L)

bin_contrast <- marginal_contrast(bin_assoc, "BinY", "A", values = c(-1, 1))
ord_contrast <- marginal_contrast(ord_cat_assoc, "OrdY", "A", values = c(-1, 1))

cat_payload <- list(
  data = as.list(cat_data),
  folds = as.integer(cat_folds),
  fit = summarize_fit(cat_fit),
  binary = list(
    association = summarize_association(bin_assoc),
    contrast = as.list(as.data.frame(bin_contrast))
  ),
  ordinal = list(
    association = summarize_association(ord_cat_assoc),
    contrast = as.list(as.data.frame(ord_contrast))
  )
)
write_json(
  cat_payload,
  file.path(out_dir, "categorical_outcomes.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 5: Survey weights and sandwich SEs ----
# Exercises the PR #12-#15 weighted measurement, linear Gaussian, binary,
# and ordinal sandwich covariance paths with deterministic positive weights.
set.seed(seed_base + 4L)
wt_data <- cat_data
wt_data$w <- exp(rnorm(nrow(wt_data), sd = 0.4))
wt_data$cluster_id <- rep(seq_len(24L), each = 10L)
# Keep folds aligned to clusters so cluster leakage checks pass.
wt_folds <- ((wt_data$cluster_id - 1L) %% 3L) + 1L

wt_fit <- fit_states(
  cat_model,
  wt_data,
  seed = 41L,
  iterations = em_iters,
  tolerance = em_tol,
  split = wt_folds,
  cluster = "cluster_id",
  design = list(weights = "w"),
  diagnostics = FALSE
)
wt_bin_assoc <- associate(wt_fit, bin_struct, folds = wt_folds, structural_repeats = 1L, seed = 42L)
wt_ord_assoc <- associate(wt_fit, ord_cat_struct, folds = wt_folds, structural_repeats = 1L, seed = 43L)

wt_payload <- list(
  data = as.list(wt_data),
  folds = as.integer(wt_folds),
  fit = summarize_fit(wt_fit),
  binary = summarize_association(wt_bin_assoc),
  ordinal = summarize_association(wt_ord_assoc)
)
write_json(
  wt_payload,
  file.path(out_dir, "survey_weights.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 6: Higher-order and gated constructs ----
# Covers nested 1D quadrature + ECME loadings for reflective second-order
# constructs and skip-logic eligibility for gated constructs.
set.seed(seed_base + 5L)
n_ho <- 240L
eta <- rnorm(n_ho)
c1 <- 0.75 * eta + sqrt(1 - 0.75^2) * rnorm(n_ho)
c2 <- 0.70 * eta + sqrt(1 - 0.70^2) * rnorm(n_ho)
c3 <- 0.65 * eta + sqrt(1 - 0.65^2) * rnorm(n_ho)
ho_data <- data.frame(
  c1_1 = c1 + rnorm(n_ho, sd = 0.6), c1_2 = c1 + rnorm(n_ho, sd = 0.6), c1_3 = c1 + rnorm(n_ho, sd = 0.6),
  c2_1 = c2 + rnorm(n_ho, sd = 0.6), c2_2 = c2 + rnorm(n_ho, sd = 0.6), c2_3 = c2 + rnorm(n_ho, sd = 0.6),
  c3_1 = c3 + rnorm(n_ho, sd = 0.6), c3_2 = c3 + rnorm(n_ho, sd = 0.6), c3_3 = c3 + rnorm(n_ho, sd = 0.6),
  ask_d = rbinom(n_ho, 1L, 0.65)
)
d_lat <- 0.6 * eta + rnorm(n_ho, sd = 0.8)
ho_data$d1 <- ifelse(ho_data$ask_d == 1L, d_lat + rnorm(n_ho, sd = 0.5), NA_real_)
ho_data$d2 <- ifelse(ho_data$ask_d == 1L, d_lat + rnorm(n_ho, sd = 0.5), NA_real_)
ho_data$d3 <- ifelse(ho_data$ask_d == 1L, d_lat + rnorm(n_ho, sd = 0.5), NA_real_)
ho_folds <- rep(1:3, length.out = n_ho)

ho_model <- specify_measurement(
  C1 = continuous("c1_1", "c1_2", "c1_3"),
  C2 = continuous("c2_1", "c2_2", "c2_3"),
  C3 = continuous("c3_1", "c3_2", "c3_3"),
  H = higher_order("C1", "C2", "C3"),
  D = gated(continuous("d1", "d2", "d3"), given = ~ ask_d == 1),
  folds = 3L
)
ho_fit <- fit_states(
  ho_model,
  ho_data,
  seed = 51L,
  iterations = em_iters,
  tolerance = em_tol,
  split = ho_folds,
  diagnostics = FALSE
)
ho_struct <- specify_structure(D ~ linear(H), order = c("C1", "C2", "C3", "H", "D"))
ho_assoc <- associate(ho_fit, ho_struct, folds = ho_folds, structural_repeats = 1L, seed = 52L)

ho_payload <- list(
  data = as.list(ho_data),
  folds = as.integer(ho_folds),
  fit = summarize_fit(ho_fit),
  higher_order_diagnostics = if (is.null(ho_fit$higher_order_diagnostics)) NULL else {
    as.list(ho_fit$higher_order_diagnostics)
  },
  higher_order_local_fit = if (is.null(ho_fit$higher_order_local_fit)) NULL else {
    as.list(ho_fit$higher_order_local_fit)
  },
  association = summarize_association(ho_assoc)
)
write_json(
  ho_payload,
  file.path(out_dir, "higher_order_gated.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture 7: Micro-fixtures for splines::ns, hinge basis, PGD, and polr ----
# Isolating the trickiest R-to-Python numerical helpers lets Phase 2 verify
# basis functions and ordinal likelihood optimization before full integration.
set.seed(seed_base + 6L)
x_vec <- sort(rnorm(80))
ns3 <- splines::ns(x_vec, df = 3L)
ns4 <- splines::ns(x_vec, df = 4L)
hinge_knots <- as.numeric(quantile(x_vec, c(0.20, 0.50, 0.80), names = FALSE))
hinge_mat <- cssem:::.hinge_basis(x_vec, hinge_knots)
y_mono <- 1.2 + 0.8 * x_vec + 0.3 * pmin(0, x_vec) + rnorm(80, sd = 0.25)
design_mono <- cbind(1, hinge_mat)
pgd_coef <- cssem:::.projected_least_squares(
  design_mono,
  y_mono,
  constrained = seq.int(2L, ncol(design_mono)),
  directions = rep(1L, ncol(hinge_mat))
)

polr_frame <- data.frame(
  y = ordered(cat_data$ord_y),
  x1 = cat_fit$locked_scores$A,
  x2 = cat_fit$locked_scores$B
)
polr_fit <- MASS::polr(y ~ x1 + x2, data = polr_frame, Hess = TRUE, method = "logistic")

micro_payload <- list(
  x = as.numeric(x_vec),
  ns3 = list(
    knots = as.numeric(attr(ns3, "knots")),
    boundary = as.numeric(attr(ns3, "Boundary.knots")),
    basis = unname(lapply(seq_len(nrow(ns3)), function(i) as.numeric(ns3[i, ])))
  ),
  ns4 = list(
    knots = as.numeric(attr(ns4, "knots")),
    boundary = as.numeric(attr(ns4, "Boundary.knots")),
    basis = unname(lapply(seq_len(nrow(ns4)), function(i) as.numeric(ns4[i, ])))
  ),
  hinge = list(
    knots = hinge_knots,
    y = as.numeric(y_mono),
    basis = unname(lapply(seq_len(nrow(hinge_mat)), function(i) as.numeric(hinge_mat[i, ]))),
    pgd_coef = as.numeric(pgd_coef)
  ),
  polr = list(
    y = as.integer(cat_data$ord_y),
    x1 = as.numeric(cat_fit$locked_scores$A),
    x2 = as.numeric(cat_fit$locked_scores$B),
    coef = as.numeric(polr_fit$coefficients),
    zeta = as.numeric(polr_fit$zeta),
    se = as.numeric(sqrt(diag(vcov(polr_fit))))
  )
)
write_json(
  micro_payload,
  file.path(out_dir, "splines_and_polr.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)

# ---- Fixture manifest ----
# Record the exact R version, package version, and exported files for auditing.
manifest <- list(
  r_version = R.version.string,
  cssem_version = as.character(packageVersion("cssem")),
  baseline_sha = baseline_sha,
  seed_base = seed_base,
  fixtures = sort(list.files(out_dir, pattern = "\\.json$"))
)
write_json(
  manifest,
  file.path(out_dir, "manifest.json"),
  auto_unbox = TRUE, digits = digits_out, pretty = TRUE, na = "null"
)
cat("Exported", length(manifest$fixtures), "fixture file(s) to", out_dir, "\n")
