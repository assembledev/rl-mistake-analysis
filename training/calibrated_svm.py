"""Fit and export a replay-grouped, sigmoid-calibrated RBF SVM."""

import numpy as np
from onnx import TensorProto, compose, helper, numpy_helper
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn import config_context
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from training.onnx_preprocessing import register_imputer


def class_weights(labels, power):
    counts = np.bincount(labels, minlength=2)
    if not counts.all():
        raise ValueError("Weighting requires both classes")
    weights = (len(labels) / (2 * counts)) ** power
    weights /= weights[labels].mean()
    return weights, {
        "training_class_counts": counts.tolist(),
        "training_class_weights": weights.tolist(),
    }


class FoldWeightedSVC(SVC):
    """Derive weights after the calibration split, never from validation labels."""

    def __init__(self, *, C, gamma, random_state, weight_power=None):
        super().__init__(kernel="rbf", C=C, gamma=gamma, random_state=random_state)
        self.weight_power = weight_power

    def fit(self, X, y):
        if self.weight_power is None:
            return super().fit(X, y)
        weights, self.weighting_ = class_weights(y, self.weight_power)
        return super().fit(X, y, sample_weight=weights[y])


def rbf(*, C, gamma, random_state, calibration_folds, calibration_seed):
    pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            ),
            ("scaler", StandardScaler()),
            (
                "classifier",
                FoldWeightedSVC(
                    C=C,
                    gamma=gamma,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return CalibratedClassifierCV(
        pipeline,
        method="sigmoid",
        cv=StratifiedGroupKFold(
            calibration_folds, shuffle=True, random_state=calibration_seed
        ),
        ensemble=True,
        n_jobs=1,
    )


class OriginalValidationGroupKFold(StratifiedGroupKFold):
    """Fit every view of training replays and calibrate only original views."""

    __metadata_request__split = {"original": True}

    def split(self, X, y, groups=None, *, original=None):
        groups, labels = np.asarray(groups), np.asarray(y)
        original = np.asarray(original)
        if (
            original.dtype != np.bool_
            or original.shape != labels.shape
            or groups.shape != original.shape
            or not original.any()
            or set(groups[original]) != set(groups)
        ):
            raise ValueError(
                "Every augmented recording requires explicit original views"
            )
        source = np.flatnonzero(original)
        for fitting, validation in super().split(
            X[source], labels[source], groups[source]
        ):
            fitting = np.flatnonzero(np.isin(groups, groups[source[fitting]]))
            validation = source[validation]
            for indices in (fitting, validation):
                if not np.array_equal(np.unique(labels[indices]), [0, 1]):
                    raise ValueError(
                        "Augmented calibration folds require both binary classes"
                    )
            yield fitting, validation


def fit(model, features, labels, groups, *, original=None, weight_power=None):
    if groups is None:
        raise ValueError("Calibrated SVM fitting requires replay groups")
    model.estimator.set_params(classifier__weight_power=weight_power)
    parameters = {}
    with config_context(enable_metadata_routing=True):
        if original is not None:
            model.cv = OriginalValidationGroupKFold(
                model.cv.n_splits,
                shuffle=model.cv.shuffle,
                random_state=model.cv.random_state,
            )
            parameters["original"] = original
        model.fit(features, labels, groups=groups, **parameters)
    return model


def fold_probability(fitted, prepared, prefix, nodes, constants):
    pipeline = fitted.estimator
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    if (
        classifier.kernel != "rbf"
        or not scaler.with_mean
        or not scaler.with_std
        or not np.array_equal(classifier.classes_, [0, 1])
        or len(fitted.calibrators) != 1
    ):
        raise ValueError(
            "Expected a centered, scaled binary RBF SVM with sigmoid calibration"
        )

    def constant(name, values, dtype=np.float64):
        name = prefix + name
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
        return name

    def node(operation, inputs, output, **attributes):
        output = prefix + output
        nodes.append(helper.make_node(operation, inputs, [output], **attributes))
        return output

    values = node("Cast", [prepared], "double_imputed", to=TensorProto.DOUBLE)
    centered = node("Sub", [values, constant("means", scaler.mean_)], "centered")
    # StandardScaler rounds each in-place operation to the input dtype.
    centered_float = node("Cast", [centered], "centered_float", to=TensorProto.FLOAT)
    centered = node("Cast", [centered_float], "centered_double", to=TensorProto.DOUBLE)
    scaled = node("Div", [centered, constant("scales", scaler.scale_)], "scaled")
    scaled_float = node("Cast", [scaled], "scaled_float", to=TensorProto.FLOAT)
    scaled = node("Cast", [scaled_float], "scaled_double", to=TensorProto.DOUBLE)

    supports = classifier.support_vectors_
    product = node("MatMul", [scaled, constant("supports", supports.T)], "dot_product")
    squared = node("Mul", [scaled, scaled], "squared")
    norms = node(
        "ReduceSum", [squared, constant("axis", [1], np.int64)], "norms", keepdims=1
    )
    support_norms = constant("support_norms", np.sum(supports * supports, axis=1))
    summed_norms = node("Add", [norms, support_norms], "summed_norms")
    doubled_product = node("Mul", [product, constant("two", 2)], "doubled_product")
    squared_distance = node("Sub", [summed_norms, doubled_product], "squared_distance")
    distance = node("Max", [squared_distance, constant("zero", 0)], "distance")
    exponent = node(
        "Mul", [distance, constant("negative_gamma", -classifier._gamma)], "exponent"
    )
    kernels = node("Exp", [exponent], "kernels")
    weighted_kernels = node(
        "MatMul",
        [kernels, constant("dual_coefficients", classifier.dual_coef_.T)],
        "weighted_kernels",
    )
    margin = node(
        "Add",
        [weighted_kernels, constant("intercept", classifier.intercept_)],
        "margin",
    )
    calibrator = fitted.calibrators[0]
    weighted = node("Mul", [margin, constant("slope", [-calibrator.a_])], "weighted")
    log_odds = node("Add", [weighted, constant("offset", [-calibrator.b_])], "log_odds")
    return node("Sigmoid", [log_odds], "probability")


def export(model, example):
    """Export each calibrated pipeline and average its positive probability."""
    if model.method != "sigmoid" or not model.ensemble:
        raise ValueError("SVM export requires an ensemble of sigmoid calibrators")
    register_imputer()
    nodes, constants, probabilities, opsets = [], [], [], {}
    for index, fitted in enumerate(model.calibrated_classifiers_):
        part = convert_sklearn(
            fitted.estimator.named_steps["imputer"],
            initial_types=[("features", FloatTensorType([None, example.shape[1]]))],
            target_opset=13,
        )
        prefix = f"fold_{index}_"
        part = compose.add_prefix(part, prefix)
        for node in part.graph.node:
            for position, name in enumerate(node.input):
                if name == prefix + "features":
                    node.input[position] = "features"
        nodes.extend(part.graph.node)
        constants.extend(part.graph.initializer)
        for item in part.opset_import:
            if item.domain in opsets and opsets[item.domain] != item.version:
                raise ValueError("SVM pipeline exports use inconsistent ONNX opsets")
            opsets[item.domain] = item.version
        probabilities.append(
            fold_probability(
                fitted, part.graph.output[0].name, prefix, nodes, constants
            )
        )
    constants.append(
        numpy_helper.from_array(
            np.asarray([len(probabilities)], dtype=np.float64), "fold_count"
        )
    )
    nodes.extend(
        [
            helper.make_node("Sum", probabilities, ["probability_sum"]),
            helper.make_node("Div", ["probability_sum", "fold_count"], ["probability"]),
            helper.make_node("Cast", ["probability"], ["score"], to=TensorProto.FLOAT),
        ]
    )
    return helper.make_model(
        helper.make_graph(
            nodes,
            "calibrated_svm",
            [
                helper.make_tensor_value_info(
                    "features", TensorProto.FLOAT, [None, example.shape[1]]
                )
            ],
            [helper.make_tensor_value_info("score", TensorProto.FLOAT, [None, 1])],
            initializer=constants,
        ),
        opset_imports=[
            helper.make_opsetid(domain, version) for domain, version in opsets.items()
        ],
        ir_version=8,
    )
