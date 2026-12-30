# V6.3 authentic-function fixture driver. Does not edit the sourced functions.
# R --vanilla --slave -f r_reference_driver.R --args source.R input_dir output_dir
# Input matrices: observation rows, node columns. Output matrices: headerless CSV.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Expected source.R input_dir output_dir")
options(digits = 17, scipen = 0)
suppressPackageStartupMessages(library(matrixStats))
source_file <- normalizePath(args[1], mustWork = TRUE)
input_dir <- normalizePath(args[2], mustWork = TRUE)
output_dir <- args[3]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_dir <- normalizePath(output_dir, mustWork = TRUE)
ref <- new.env(parent = globalenv())
sys.source(source_file, envir = ref)
required <- c("margins_to_frechet", "omega_A", "sigma_M_I", "A_generations",
              "mwp_gr_eps", "omega_caus_order", "sigma_M", "pair_sigma_diff",
              "sigma_i_aj_aI_diff", "causord_eps_a")
stopifnot(all(vapply(required, exists, logical(1), envir = ref, inherits = FALSE)))
original <- mget(required, envir = ref, inherits = FALSE)
state <- new.env(parent = emptyenv())

csv <- function(x, path) write.csv(x, path, row.names = FALSE, na = "")
matrix_csv <- function(x, path) {
  write.table(x, path, sep = ",", row.names = FALSE, col.names = FALSE,
              quote = FALSE, na = "NaN")
}
pipe <- function(x) paste(x, collapse = "|")
node_labels <- function(x) {
  if (!is.null(rownames(x))) return(rownames(x))
  if (is.null(dim(x))) return("unknown")
  as.character(seq_len(nrow(x)) - 1L)
}
new_call <- function() {
  state$counter <- state$counter + 1L
  state$counter
}
blank_scalar <- function() {
  list(call_id = NA_integer_, parent_call = NA_integer_, function_name = "",
       phase = "", stage = "", candidate = NA_integer_, comparator = NA_integer_,
       nodes = "", subset_spec = "", weights = "", k = NA_integer_,
       n_total = NA_integer_, n_selected = NA_integer_, cutoff_radius2 = NA_real_,
       normalization = "", angular_mass = NA_real_, effective_mass = NA_real_,
       value = NA_real_, output_dimensions = "", status = "OK", error = "")
}
add_scalar <- function(fields) {
  row <- blank_scalar()
  for (name in names(fields)) row[[name]] <- fields[[name]]
  state$scalar[[length(state$scalar) + 1L]] <- as.data.frame(row, stringsAsFactors = FALSE)
}
ctx_value <- function(key, fallback = "") {
  value <- state$ctx[[key]]
  if (is.null(value)) fallback else value
}
context_fields <- function() {
  list(parent_call = ctx_value("call", NA_integer_), phase = ctx_value("phase"),
       stage = ctx_value("stage"), candidate = ctx_value("candidate", NA_integer_),
       comparator = ctx_value("comparator", NA_integer_))
}
with_context <- function(context, expression) {
  old <- state$ctx
  state$ctx <- context
  on.exit(state$ctx <- old, add = TRUE)
  force(expression)
}
call_original <- function(fun, arguments, error_fields) {
  tryCatch(do.call(original[[fun]], arguments), error = function(e) {
    error_fields$status <- "ERROR"
    error_fields$error <- conditionMessage(e)
    add_scalar(error_fields)
    stop(e)
  })
}
omega_capture <- function(x, k, value, kind, id) {
  # Calculations here are logging only; the original function's return is used.
  xm <- if (is.null(dim(x))) matrix(x, nrow = 1L) else x
  radius2 <- colSums(xm^2)
  cutoff <- sort(radius2, decreasing = TRUE)[k]
  selected <- which(radius2 >= cutoff)
  base <- ctx_value("base_input", xm)
  if (is.null(dim(base))) base <- matrix(base, nrow = 1L)
  base_radius2 <- colSums(base^2)
  fields <- c(list(call_id = id, function_name = kind, nodes = pipe(ctx_value("nodes", node_labels(xm))),
                   weights = pipe(ctx_value("weights", rep(1, nrow(xm)))),
                   k = k, n_total = ncol(xm), n_selected = length(selected),
                   cutoff_radius2 = cutoff, normalization = ctx_value("normalization"),
                   angular_mass = ctx_value("mass", NA_real_),
                   effective_mass = ctx_value("effective_mass", NA_real_),
                   output_dimensions = pipe(dim(value))), context_fields())
  add_scalar(fields)
  if (!state$full_trace) return(invisible(NULL))
  csv(data.frame(observation = seq_len(ncol(xm)) - 1L,
                 unweighted_radius2 = base_radius2, weighted_radius2 = radius2,
                 unweighted_radius = sqrt(base_radius2), weighted_radius = sqrt(radius2),
                 cutoff_radius2 = rep(cutoff, ncol(xm)),
                 selected = seq_len(ncol(xm)) %in% selected),
      file.path(state$case_dir, "trace", sprintf("%06d_radii.csv", id)))
  w <- value
  if (is.null(dim(w))) {
    # Preserve the fact that the actual return dropped dimensions in scalar_trace.
    nr <- if (kind == "omega_A") nrow(xm) + 1L else nrow(xm)
    w <- matrix(w, nrow = nr)
  }
  labels <- as.character(ctx_value("nodes", node_labels(xm)))
  if (nrow(w) > length(labels)) labels <- c(labels, rep("dummy_zero", nrow(w)-length(labels)))
  csv(data.frame(observation = rep(selected - 1L, each = nrow(w)),
                 component_position = rep(seq_len(nrow(w)) - 1L, times = ncol(w)),
                 node = rep(labels, times = ncol(w)), omega_squared = as.vector(w)),
      file.path(state$case_dir, "trace", sprintf("%06d_angular.csv", id)))
  invisible(NULL)
}

ref$omega_A <- function(x, k) {
  id <- new_call()
  fields <- c(list(call_id = id, function_name = "omega_A", k = k), context_fields())
  value <- call_original("omega_A", list(x = x, k = k), fields)
  omega_capture(x, k, value, "omega_A", id)
  value
}
ref$omega_caus_order <- function(x, k) {
  id <- new_call()
  fields <- c(list(call_id = id, function_name = "omega_caus_order", k = k), context_fields())
  value <- call_original("omega_caus_order", list(x = x, k = k), fields)
  omega_capture(x, k, value, "omega_caus_order", id)
  value
}
ref$sigma_M_I <- function(x, I, k) {
  id <- new_call()
  subset <- seq_len(nrow(x))[I]
  local <- x[subset, , drop = FALSE]
  # Negative exclusions are part of the authentic R interface.
  mass <- if (min(I) < 0) nrow(local) else length(I)
  context <- list(call = id, phase = "coefficients", stage = "algorithm2",
                  nodes = node_labels(local), weights = rep(1, nrow(local)),
                  base_input = local, mass = mass, effective_mass = mass,
                  normalization = "mean_over_actual_selected_count")
  fields <- list(call_id = id, function_name = "sigma_M_I", phase = "coefficients",
                 stage = "algorithm2", nodes = pipe(node_labels(local)),
                 subset_spec = pipe(I), weights = pipe(rep(1, nrow(local))), k = k,
                 n_total = ncol(x), angular_mass = mass, effective_mass = mass,
                 normalization = "mean_over_actual_selected_count")
  value <- with_context(context, call_original("sigma_M_I", list(x=x, I=I, k=k), fields))
  fields$value <- value
  add_scalar(fields)
  value
}
ref$sigma_M <- function(x, k) {
  id <- new_call()
  old <- state$ctx
  # pair_sigma_diff calls sigma_M once unweighted, then once with (a,1).
  state$pair_sigma_count <- state$pair_sigma_count + 1L
  weighted <- state$pair_sigma_count == 2L
  context <- old
  context$call <- id
  context$weights <- if (weighted) c(old$a, 1) else c(1, 1)
  context$mass <- 2
  context$effective_mass <- if (weighted) 1 + old$a^2 else 2
  context$normalization <- "sum_divided_by_nominal_k"
  fields <- c(list(call_id = id, function_name = "sigma_M", nodes = pipe(old$nodes),
                   weights = pipe(context$weights), k = k, n_total = ncol(x),
                   angular_mass = 2, effective_mass = context$effective_mass,
                   normalization = context$normalization), context_fields())
  value <- with_context(context, call_original("sigma_M", list(x=x, k=k), fields))
  fields$value <- value
  add_scalar(fields)
  value
}
add_order <- function(fields) {
  state$order_scores[[length(state$order_scores) + 1L]] <- as.data.frame(fields, stringsAsFactors=FALSE)
}
ref$pair_sigma_diff <- function(z, a, k) {
  id <- new_call()
  nodes <- node_labels(z)
  context <- list(call = id, phase = "order", stage = "initial", nodes = nodes,
                  candidate = as.integer(nodes[1]), comparator = as.integer(nodes[2]),
                  a = a, base_input = z)
  fields <- list(call_id=id, function_name="pair_sigma_diff", phase="order", stage="initial",
                 candidate=context$candidate, comparator=context$comparator,
                 nodes=pipe(nodes), k=k, n_total=ncol(z))
  state$pair_sigma_count <- 0L
  value <- with_context(context, call_original("pair_sigma_diff", list(z=z,a=a,k=k), fields))
  fields$value <- value
  add_scalar(fields)
  add_order(list(call_id=id, stage="initial", candidate=context$candidate,
                 comparator=context$comparator, conditioned_nodes="", value=value,
                 diagonal_overwritten_with_inf=context$candidate==context$comparator))
  value
}
ref$sigma_i_aj_aI_diff <- function(x, ijI, k, a) {
  id <- new_call()
  nodes <- rownames(x)[ijI]
  conditioned <- if (length(ijI)>2L) pipe(nodes[-c(1,2)]) else ""
  stage <- paste0("conditioned_", conditioned)
  context <- list(call=id, phase="order", stage=stage, nodes=nodes,
                  candidate=as.integer(nodes[2]), comparator=as.integer(nodes[1]),
                  base_input=x[ijI,,drop=FALSE], weights=c(1,rep(a,length(ijI)-1)),
                  mass=1+a^2*(length(ijI)-1), effective_mass=1+a^2*(length(ijI)-1),
                  normalization="sum_divided_by_nominal_k")
  fields <- list(call_id=id, function_name="sigma_i_aj_aI_diff", phase="order", stage=stage,
                 candidate=context$candidate, comparator=context$comparator, nodes=pipe(nodes),
                 subset_spec=pipe(ijI), weights=pipe(context$weights), k=k, n_total=ncol(x),
                 angular_mass=context$mass, effective_mass=context$effective_mass,
                 normalization=context$normalization)
  value <- with_context(context, call_original("sigma_i_aj_aI_diff", list(x=x,ijI=ijI,k=k,a=a), fields))
  fields$value <- value
  add_scalar(fields)
  add_order(list(call_id=id, stage=stage, candidate=context$candidate,
                 comparator=context$comparator, conditioned_nodes=conditioned, value=value,
                 diagonal_overwritten_with_inf=context$candidate==context$comparator))
  value
}

resolve_input <- function(path) {
  if (grepl("^/", path)) path else file.path(input_dir,path)
}
parameter <- function(row, key, default) {
  if (!(key %in% names(row)) || is.na(row[[key]]) || !nzchar(as.character(row[[key]]))) default else row[[key]]
}
generation_table <- function(groups) {
  do.call(rbind, lapply(seq_along(groups),function(g) {
    nodes <- as.integer(groups[[g]])-1L
    if (!length(nodes)) nodes <- NA_integer_
    data.frame(generation=g-1L, within_generation=seq_along(nodes)-1L,node=nodes)
  }))
}
known_order <- function(path,d) {
  table <- read.csv(path, stringsAsFactors=FALSE, na.strings=c("","NA","NaN"))
  if (!all(c("generation","node") %in% names(table))) stop("Known groups need generation,node")
  levels <- sort(unique(table$generation))
  groups <- lapply(levels,function(g) as.integer(na.omit(table$node[table$generation==g]))+1L)
  order <- unlist(rev(groups),use.names=FALSE)
  if (!identical(sort(order),seq_len(d))) stop("Known groups must include each node exactly once")
  list(I=order,generations=groups)
}
finish_traces <- function(eps) {
  if (length(state$scalar)) csv(do.call(rbind,state$scalar),file.path(state$case_dir,"scalar_trace.csv"))
  else csv(as.data.frame(blank_scalar(),stringsAsFactors=FALSE)[FALSE,],file.path(state$case_dir,"scalar_trace.csv"))
  if (!length(state$order_scores)) {
    csv(data.frame(call_id=integer(),stage=character(),candidate=integer(),comparator=integer(),
                   conditioned_nodes=character(),value=double(),diagonal_overwritten_with_inf=logical()),
        file.path(state$case_dir,"order_scores.csv"))
    csv(data.frame(stage=character(),candidate=integer(),minimum=double(),best_minimum=double(),
                   tolerance=double(),selected=logical()),file.path(state$case_dir,"order_min_scores.csv"))
    return(invisible(NULL))
  }
  scores <- do.call(rbind,state$order_scores)
  csv(scores,file.path(state$case_dir,"order_scores.csv"))
  minima <- list()
  for (stage in unique(scores$stage)) {
    subset <- scores[scores$stage==stage,,drop=FALSE]
    subset$value[subset$diagonal_overwritten_with_inf] <- Inf
    candidates <- unique(subset$candidate)
    values <- vapply(candidates,function(node) min(subset$value[subset$candidate==node]),numeric(1))
    best <- max(values)
    tolerance <- abs(eps*best)
    minima[[length(minima)+1L]] <- data.frame(stage=stage,candidate=candidates,minimum=values,
                                            best_minimum=best,tolerance=tolerance,
                                            selected=abs(values-best)<=tolerance)
  }
  csv(do.call(rbind,minima),file.path(state$case_dir,"order_min_scores.csv"))
}

cases <- read.csv(file.path(input_dir,"cases.csv"),stringsAsFactors=FALSE,
                  na.strings=c("","NA","NaN"),check.names=FALSE)
needed <- c("case_id","input_path","already_frechet","k1","k2","a","eps","delta")
stopifnot(all(needed %in% names(cases)), !anyDuplicated(cases$case_id))
capture.output(sessionInfo(),file=file.path(output_dir,"R_SESSION_INFO.txt"))
csv(data.frame(source_path=source_file,source_md5=unname(tools::md5sum(source_file)),
               R_version=as.character(getRversion()),matrixStats_version=as.character(packageVersion("matrixStats")),
               postprocessing="Prior audit driver: sqrt(pmax(B,0)); row-L2 normalization; official mwp_gr_eps"),
    file.path(output_dir,"provenance.csv"))
all_status <- list()
for (case_index in seq_len(nrow(cases))) {
  row <- cases[case_index,,drop=FALSE]
  case_id <- as.character(row$case_id)
  if (!grepl("^[A-Za-z0-9_.-]+$",case_id)) stop("Unsafe case_id")
  state$case_dir <- file.path(output_dir,case_id)
  dir.create(state$case_dir,recursive=TRUE,showWarnings=FALSE)
  state$counter <- 0L
  state$scalar <- list()
  state$order_scores <- list()
  state$ctx <- list()
  state$pair_sigma_count <- 0L
  state$full_trace <- FALSE
  started <- proc.time()[["elapsed"]]
  warnings <- character()
  status <- "OK"
  failure <- ""
  stage <- "input"
  dimensions <- c(n=NA_integer_,d=NA_integer_)
  setTimeLimit(cpu=Inf,elapsed=as.numeric(parameter(row,"max_seconds",120)),transient=TRUE)
  tryCatch(withCallingHandlers({
    X <- as.matrix(read.csv(resolve_input(row$input_path),header=as.logical(as.integer(parameter(row,"input_header",1))),
                            check.names=FALSE))
    storage.mode(X) <- "double"
    dimensions <- c(n=nrow(X),d=ncol(X))
    # Financial subsets can be small-dimensional but have thousands of rows.
    # Full observation-level traces are reserved for explicitly labelled hand cases.
    state$full_trace <- ncol(X)<=6L && as.character(parameter(row,"kind","hand"))=="hand"
    if (state$full_trace) dir.create(file.path(state$case_dir,"trace"),showWarnings=FALSE)
    x <- t(X)
    stage <- "margins"
    if (!as.logical(as.integer(row$already_frechet))) x <- ref$margins_to_frechet(x)
    rownames(x) <- as.character(seq_len(nrow(x))-1L)
    matrix_csv(t(x),file.path(state$case_dir,"F.csv"))
    stage <- "order"
    mode <- as.character(parameter(row,"order_mode","inferred"))
    if (mode=="known") {
      fit <- known_order(resolve_input(as.character(parameter(row,"known_groups_path",""))),nrow(x))
    } else if (mode=="inferred") {
      fit <- ref$causord_eps_a(x,as.numeric(row$a),as.integer(row$k1),as.numeric(row$eps))
    } else stop("order_mode must be known or inferred")
    csv(generation_table(fit$generations),file.path(state$case_dir,"generations.csv"))
    csv(data.frame(sink_position=seq_along(fit$I)-1L,node=as.integer(fit$I)-1L),file.path(state$case_dir,"order.csv"))
    stage <- "coefficients"
    ordered <- x[fit$I,,drop=FALSE]
    B <- ref$A_generations(ordered,as.integer(row$k2),fit$generations)
    matrix_csv(B,file.path(state$case_dir,"B_ordered.csv"))
    mapped <- matrix(0,nrow(x),nrow(x))
    mapped[fit$I,fit$I] <- B
    matrix_csv(mapped,file.path(state$case_dir,"B_mapped.csv"))
    # These are explicit driver conventions, not an unavailable historical author driver.
    stage <- "driver_clipping_and_normalization"
    clipped <- pmax(B,0)
    matrix_csv(clipped,file.path(state$case_dir,"A2_clipped_ordered.csv"))
    mapped[fit$I,fit$I] <- clipped
    matrix_csv(mapped,file.path(state$case_dir,"A2_clipped.csv"))
    root <- sqrt(clipped)
    mapped[fit$I,fit$I] <- root
    matrix_csv(mapped,file.path(state$case_dir,"A_unnormalized.csv"))
    A <- sweep(root,1,sqrt(rowSums(root^2)),"/")
    mapped[fit$I,fit$I] <- A
    matrix_csv(mapped,file.path(state$case_dir,"A.csv"))
    matrix_csv(A,file.path(state$case_dir,"A_ordered.csv"))
    stage <- "margins_and_edges"
    # Diagnostic H uses the same fixed-input algebra as mwp_gr_eps.
    H <- matrix(0,nrow(A),nrow(A))
    for (m in seq_len(nrow(A))) for (i in setdiff(seq_len(nrow(A)),m)) {
      mid <- rep(0,nrow(A))
      for (k in setdiff(seq_len(nrow(A)),c(i,m)))
        mid[k] <- ifelse(A[i,k]*A[k,m]>0,A[i,k]*A[k,m]/A[k,k],0)
      H[i,m] <- max(mid,na.rm=TRUE)
    }
    mapped[fit$I,fit$I] <- H
    matrix_csv(mapped,file.path(state$case_dir,"H.csv"))
    margin <- A-H
    diag(margin) <- 0
    mapped[fit$I,fit$I] <- margin
    matrix_csv(mapped,file.path(state$case_dir,"margins.csv"))
    weighted <- ref$mwp_gr_eps(A,as.numeric(row$delta))
    diag(weighted) <- 0
    mapped[fit$I,fit$I] <- weighted
    matrix_csv(mapped,file.path(state$case_dir,"weighted_adjacency.csv"))
    matrix_csv(1L*(mapped>0),file.path(state$case_dir,"adjacency.csv"))
    edge_index <- which(mapped>0,arr.ind=TRUE)
    csv(data.frame(parent=edge_index[,2]-1L,child=edge_index[,1]-1L,
                   weight=mapped[edge_index]),file.path(state$case_dir,"edges.csv"))
    stage <- "complete"
  },warning=function(w) {
    warnings <<- c(warnings,conditionMessage(w))
    invokeRestart("muffleWarning")
  }),error=function(e) {
    status <<- "ERROR"
    failure <<- conditionMessage(e)
  })
  setTimeLimit(cpu=Inf,elapsed=Inf,transient=FALSE)
  elapsed <- proc.time()[["elapsed"]]-started
  finish_traces(as.numeric(row$eps))
  result <- data.frame(case_id=case_id,status=status,last_stage=stage,error=failure,
                       warnings=pipe(unique(warnings)),n=dimensions[["n"]],d=dimensions[["d"]],
                       scalar_calls=state$counter,full_trace=state$full_trace,elapsed_seconds=elapsed)
  csv(result,file.path(state$case_dir,"status.csv"))
  all_status[[length(all_status)+1L]] <- result
  csv(do.call(rbind,all_status),file.path(output_dir,"status.csv"))
  cat(case_id,status,stage,format(elapsed,digits=6),failure,"\n")
  flush.console()
}
