
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

SUPPORTED_LANGUAGES = ("c", "cpp", "python", "java")
SUPPORTED_DATASETS = ("bigvul", "icvul", "diversevul", "devign", "realvul", "primevul")
SUPPORTED_GRAPH_ENCODERS = ("gcn", "gat")
SUPPORTED_TRANSFORMER_ENCODERS = ("graphcodebert", "sbert", "roberta")
SUPPORTED_FUSION_METHODS = ("concat", "attention", "gated")
SUPPORTED_ENSEMBLE_METHODS = ("voting", "weighted_average", "stacking")
SUPPORTED_TRAINING_MODES = ("pretrain", "finetune")
SUPPORTED_DEVICES = ("cpu", "cuda", "mps")
SUPPORTED_METRICS = ("accuracy", "precision", "recall", "macro_f1", "weighted_f1")


def _check_choice(value: str, allowed: tuple, field_name: str) -> None:
    if value not in allowed:
        raise ValueError(
            f"Invalid value '{value}' for '{field_name}'. "
            f"Allowed values: {allowed}"
        )


def _check_subset(values: List[str], allowed: tuple, field_name: str) -> None:
    invalid = [v for v in values if v not in allowed]
    if invalid:
        raise ValueError(
            f"Invalid entries {invalid} for '{field_name}'. "
            f"Allowed values: {allowed}"
        )


@dataclass
class ProjectConfig:
    name: str = "gnn-transformer-vuln-classification"
    version: str = "0.1.0"
    seed: int = 42
    output_dir: str = "outputs"
    device: str = "cpu"

    def __post_init__(self) -> None:
        _check_choice(self.device, SUPPORTED_DEVICES, "project.device")
        if self.seed < 0:
            raise ValueError("project.seed must be non-negative")


@dataclass
class SplitConfig:
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        total = round(self.train + self.val + self.test, 6)
        if total != 1.0:
            raise ValueError(
                f"data.split ratios must sum to 1.0, got {total} "
                f"(train={self.train}, val={self.val}, test={self.test})"
            )
        for name, value in (("train", self.train), ("val", self.val), ("test", self.test)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"data.split.{name} must be in [0, 1], got {value}")


@dataclass
class ExportConfig:
    enabled: bool = False
    output_dir: str = "data/processed"
    format: str = "csv"  # csv | parquet
    basename: str = "dataset"
    write_report: bool = True

    def __post_init__(self) -> None:
        _check_choice(self.format, ("csv", "parquet"), "data.export.format")


@dataclass
class DataConfig:
    datasets: List[str] = field(default_factory=lambda: ["bigvul", "devign"])
    dataset_paths: Dict[str, str] = field(default_factory=dict)
    languages: List[str] = field(default_factory=lambda: list(SUPPORTED_LANGUAGES))
    split: SplitConfig = field(default_factory=SplitConfig)
    cache_dir: str = "data/.cache"
    max_samples_per_dataset: Optional[int] = None  # None => use all available samples
    shuffle: bool = True
    
    dataset_loader_kwargs: Dict[str, Dict[str, object]] = field(default_factory=dict)
    export: ExportConfig = field(default_factory=ExportConfig)

    def __post_init__(self) -> None:
        _check_subset(self.datasets, SUPPORTED_DATASETS, "data.datasets")
        _check_subset(self.languages, SUPPORTED_LANGUAGES, "data.languages")
        if not self.datasets:
            raise ValueError("data.datasets must not be empty")
        if not self.languages:
            raise ValueError("data.languages must not be empty")
        
        missing_paths = [d for d in self.datasets if d not in self.dataset_paths]
        if missing_paths:
            raise ValueError(
                f"data.dataset_paths missing entries for selected datasets: {missing_paths}"
            )



@dataclass
class PDGConfig:
    """Future stub. Kept disabled until PDG extraction is implemented."""
    enabled: bool = False
    include_data_dependencies: bool = True
    include_control_dependencies: bool = True


@dataclass
class ASTCFGConfig:
    tree_sitter_grammars_dir: str = "third_party/tree-sitter-grammars"
    parser_build_dir: str = "build/tree-sitter"
    languages: List[str] = field(default_factory=lambda: list(SUPPORTED_LANGUAGES))
    node_feature_dim: int = 128
    edge_types: List[str] = field(
        default_factory=lambda: ["ast_child", "cfg_next", "cfg_branch_true", "cfg_branch_false"]
    )
    max_nodes_per_graph: int = 2000
    include_pdg: PDGConfig = field(default_factory=PDGConfig)

    def __post_init__(self) -> None:
        _check_subset(self.languages, SUPPORTED_LANGUAGES, "ast_cfg.languages")
        if not self.languages:
            raise ValueError("ast_cfg.languages must not be empty")
        if self.node_feature_dim <= 0:
            raise ValueError("ast_cfg.node_feature_dim must be positive")
        if self.max_nodes_per_graph <= 0:
            raise ValueError("ast_cfg.max_nodes_per_graph must be positive")
        if not self.edge_types:
            raise ValueError("ast_cfg.edge_types must not be empty")


SUPPORTED_ACTIVATIONS = ("relu", "gelu", "leaky_relu", "elu", "tanh")
SUPPORTED_NORMALIZATIONS = ("batch_norm", "layer_norm", "none")
SUPPORTED_POOLING = ("mean", "max", "attention")


@dataclass
class GraphEncoderConfig:
    type: str = "gat"
    num_layers: int = 3
    hidden_dim: int = 256
    output_dim: int = 256
    heads: int = 4  # only used when type == "gat"
    dropout: float = 0.1
    activation: str = "relu"
    use_edge_features: bool = True
    residual: bool = True
    normalization: str = "batch_norm"  # batch_norm | layer_norm | none
    pooling: str = "mean"  # mean | max | attention

    def __post_init__(self) -> None:
        _check_choice(self.type, SUPPORTED_GRAPH_ENCODERS, "graph_encoder.type")
        if self.num_layers <= 0:
            raise ValueError("graph_encoder.num_layers must be positive")
        if self.hidden_dim <= 0 or self.output_dim <= 0:
            raise ValueError("graph_encoder.hidden_dim/output_dim must be positive")
        if self.type == "gat" and self.heads <= 0:
            raise ValueError("graph_encoder.heads must be positive when type == 'gat'")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("graph_encoder.dropout must be in [0, 1)")
        _check_choice(self.activation, SUPPORTED_ACTIVATIONS, "graph_encoder.activation")
        _check_choice(self.normalization, SUPPORTED_NORMALIZATIONS, "graph_encoder.normalization")
        _check_choice(self.pooling, SUPPORTED_POOLING, "graph_encoder.pooling")


@dataclass
class TransformerConfig:
    type: str = "graphcodebert"
    checkpoint: str = "microsoft/graphcodebert-base"
    max_length: int = 512
    pooling_strategy: str = "cls"  # cls | mean | max
    freeze_base: bool = False
    long_context: "LongContextStubConfig" = None  # set in __post_init__

    def __post_init__(self) -> None:
        _check_choice(self.type, SUPPORTED_TRANSFORMER_ENCODERS, "transformer.type")
        if not self.checkpoint or not self.checkpoint.strip():
            raise ValueError("transformer.checkpoint must be a non-empty HuggingFace model id")
        if self.max_length <= 0:
            raise ValueError("transformer.max_length must be positive")
        if self.pooling_strategy not in ("cls", "mean", "max"):
            raise ValueError("transformer.pooling_strategy must be one of: cls, mean, max")
        if self.long_context is None:
            self.long_context = LongContextStubConfig()


@dataclass
class LongContextStubConfig:
    """Future stub for long-context support (e.g. sliding window / sparse attention)."""
    enabled: bool = False
    strategy: str = "none"  # placeholder: "sliding_window", "sparse_attention", etc.


@dataclass
class FusionConfig:
    method: str = "attention"
    graph_dim: int = 256
    text_dim: int = 768
    fusion_dim: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        _check_choice(self.method, SUPPORTED_FUSION_METHODS, "fusion.method")
        if min(self.graph_dim, self.text_dim, self.fusion_dim) <= 0:
            raise ValueError("fusion dims must all be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("fusion.dropout must be in [0, 1)")


@dataclass
class BackboneConfig:
    hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    shared_output_dim: int = 256
    activation: str = "relu"
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("backbone.hidden_dims must be a non-empty list of positive ints")
        if self.shared_output_dim <= 0:
            raise ValueError("backbone.shared_output_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("backbone.dropout must be in [0, 1)")

@dataclass
class ClassificationHeadsConfig:
    languages: List[str] = field(default_factory=lambda: list(SUPPORTED_LANGUAGES))
    per_language_heads: bool = True
    vulnerability_num_classes: int = 2  # binary: vulnerable / not vulnerable
    cwe_num_classes: int = 50  # number of CWE categories covered
    head_hidden_dim: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        _check_subset(self.languages, SUPPORTED_LANGUAGES, "classification_heads.languages")
        if not self.languages:
            raise ValueError("classification_heads.languages must not be empty")
        if self.vulnerability_num_classes < 2:
            raise ValueError("classification_heads.vulnerability_num_classes must be >= 2")
        if self.cwe_num_classes < 1:
            raise ValueError("classification_heads.cwe_num_classes must be >= 1")
        if self.head_hidden_dim <= 0:
            raise ValueError("classification_heads.head_hidden_dim must be positive")


@dataclass
class EnsembleConfig:
    enabled: bool = True
    method: str = "weighted_average"
    weights: Dict[str, float] = field(
        default_factory=lambda: {"c": 1.0, "cpp": 1.0, "python": 1.0, "java": 1.0}
    )

    def __post_init__(self) -> None:
        _check_choice(self.method, SUPPORTED_ENSEMBLE_METHODS, "ensemble.method")
        if self.enabled and any(w < 0 for w in self.weights.values()):
            raise ValueError("ensemble.weights must all be non-negative")


@dataclass
class TrainingConfig:
    mode: str = "finetune"
    batch_size: int = 16
    epochs: int = 20
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    scheduler: str = "linear_warmup"
    warmup_ratio: float = 0.06
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 5
    target_accuracy: float = 0.85
    target_recall: float = 0.80

    def __post_init__(self) -> None:
        _check_choice(self.mode, SUPPORTED_TRAINING_MODES, "training.mode")
        if self.batch_size <= 0:
            raise ValueError("training.batch_size must be positive")
        if self.epochs <= 0:
            raise ValueError("training.epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("training.learning_rate must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("training.gradient_accumulation_steps must be positive")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("training.warmup_ratio must be in [0, 1)")
        if not 0.0 < self.target_accuracy <= 1.0:
            raise ValueError("training.target_accuracy must be in (0, 1]")
        if not 0.0 < self.target_recall <= 1.0:
            raise ValueError("training.target_recall must be in (0, 1]")



@dataclass
class EvaluationConfig:
    # macro_f1 is included by default because CWE classification is multi-class
    # and multi-class problems are often class-imbalanced; macro_f1 weights
    # every CWE category equally rather than being dominated by frequent ones.
    metrics: List[str] = field(
        default_factory=lambda: ["accuracy", "precision", "recall", "macro_f1"]
    )
    cwe_averaging: str = "macro"  # macro | weighted | micro (applies to precision/recall/f1)
    save_confusion_matrix: bool = True

    def __post_init__(self) -> None:
        _check_subset(self.metrics, SUPPORTED_METRICS, "evaluation.metrics")
        if not self.metrics:
            raise ValueError("evaluation.metrics must not be empty")
        if self.cwe_averaging not in ("macro", "weighted", "micro"):
            raise ValueError("evaluation.cwe_averaging must be one of: macro, weighted, micro")



@dataclass
class LoggingConfig:
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"
    log_level: str = "INFO"
    save_every_n_epochs: int = 1
    use_tensorboard: bool = True

    def __post_init__(self) -> None:
        valid_levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        _check_choice(self.log_level, valid_levels, "logging.log_level")
        if self.save_every_n_epochs <= 0:
            raise ValueError("logging.save_every_n_epochs must be positive")


@dataclass
class ExperimentConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ast_cfg: ASTCFGConfig = field(default_factory=ASTCFGConfig)
    graph_encoder: GraphEncoderConfig = field(default_factory=GraphEncoderConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    classification_heads: ClassificationHeadsConfig = field(
        default_factory=ClassificationHeadsConfig
    )
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        # Cross-section consistency checks that no single sub-config can express.
        if self.data.languages != self.ast_cfg.languages:
            # Not a hard error - just make sure ast_cfg covers everything data needs.
            missing = set(self.data.languages) - set(self.ast_cfg.languages)
            if missing:
                raise ValueError(
                    f"ast_cfg.languages is missing languages required by data.languages: {missing}"
                )
        if self.data.languages != self.classification_heads.languages:
            missing = set(self.data.languages) - set(self.classification_heads.languages)
            if missing:
                raise ValueError(
                    "classification_heads.languages is missing languages required by "
                    f"data.languages: {missing}"
                )
        if self.fusion.graph_dim != self.graph_encoder.output_dim:
            raise ValueError(
                f"fusion.graph_dim ({self.fusion.graph_dim}) must equal "
                f"graph_encoder.output_dim ({self.graph_encoder.output_dim})"
            )
