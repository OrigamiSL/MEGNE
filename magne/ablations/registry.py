"""Explicit models for the eight reduced variants; GDNN is a read-only reference."""

DEFINITION = 'whole_MAGNE_information_routes_v4'

VARIANTS = {
 'gdnn_full': {'family':'reference','representation':'retained full MAGNE/GDNN','description':'Read-only retained production results; never retrain through ablation entry points.'},
 'euclidean': {'family':'distance','representation':'standardized ordered content only','description':'Content-only mean squared Euclidean attention; no statistics, quantiles or age bias.'},
 'manhattan': {'family':'distance','representation':'standardized ordered content only','description':'Content-only mean Manhattan attention; no statistics, quantiles or age bias.'},
 'cosine': {'family':'distance','representation':'standardized ordered content only','description':'Content-only cosine attention; no statistics, quantiles or age bias.'},
 'wasserstein2': {'family':'distance','representation':'raw empirical quantile coordinates only','description':'W2 set attention and distribution-derived Values; no content QK, ordered convolution, time bias or current-query readout.'},
 'volterra2': {'family':'distance','representation':'standardized ordered content only','description':'First/second-order Volterra content-feature attention; no statistics, quantiles or age bias.'},
 'only_d1': {'family':'component','representation':'patch mean and standard deviation only','description':'Structural location-scale-only encoder; no distributional shape or ordered evolution in scores, Values or pooling.'},
 'only_d2': {'family':'component','representation':'standardized empirical quantile coordinates only','description':'Structural shape-only encoder; location/scale are discarded after normalization; no conditional norm or ordered/time route.'},
 'only_d3': {'family':'component','representation':'ordinal time ordering only','description':'Average-rank temporal content; no amplitude, quantile, history-summary or raw-sensor neural conditioning routes.'},
}

TRAINABLE_VARIANTS = tuple(name for name in VARIANTS if name != 'gdnn_full')
DISTANCE_VARIANTS = tuple(name for name in TRAINABLE_VARIANTS if VARIANTS[name]['family'] == 'distance')
COMPONENT_VARIANTS = tuple(name for name in TRAINABLE_VARIANTS if VARIANTS[name]['family'] == 'component')
for _name in TRAINABLE_VARIANTS:
    VARIANTS[_name]['model_py'] = f'magne/ablations/models/{_name}.py'
    VARIANTS[_name]['forbidden_neural_routes'] = [
        '68D history summary', 'previous minus first sensor', 'first sensor',
        'raw previous sensor process condition', 'direct observation age/day/gap condition',
    ]
    VARIANTS[_name]['measurement'] = 'allowed_features_with_training_fitted_gaussian_sufficient_projection'
