"""Native full-model routes for the fixed five-seed validation benchmark.

This module adds routing and reconstruction only. Each experiment retains its
own existing implementation, data adapter and information boundary. Old
MAE-selected predictions are not re-labelled as validation-MSE selections.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SEEDS = (2026, 2027, 2028, 2029, 2030)
FOLDS = (1, 2, 3, 4)
GEOMETRY = ('euclidean', 'manhattan', 'cosine', 'wasserstein2', 'volterra2',
            'only_d1', 'only_d2', 'only_d3')
METHODS = ('nonstationary', 'timemixer', 'cfc', 'smolk', 'tphate', 'no_gdnn')
ORDERS = ('p_0', 'p_1', 'p_2', 'p_8', 'p_16')
VARIANTS = GEOMETRY + METHODS + ORDERS
CORRECTED_GEOMETRY = ('wasserstein2', 'only_d1', 'volterra2')
METADATA_AUXILIARY = 'scripts.experiments.event_local_response.objective.EventLocalObjective'
DIFFERENCE_AUXILIARY = 'scripts.experiments.J_sensor_differences.objective.EventLocalObjective'


def _import(path):
    return importlib.import_module(path)


@dataclass(frozen=True)
class ModelSpec:
    variant: str
    family: str
    module_path: str
    definition_module_path: str
    data_module_path: str
    modes: int
    scan_kind: str
    gaussian_state_dimension: int
    observation_dimension: int
    sensor_differences: bool = False
    observation_warmup: int = 5
    auxiliary_weight: float = 1.
    auxiliary_class_path: str = METADATA_AUXILIARY
    sensor_information: str = ''

    @property
    def trainable_this_round(self):
        return True

    @property
    def use_sensor_differences(self):
        return self.sensor_differences

    def describe(self):
        return asdict(self)

    def _module(self):
        return _import(self.module_path)

    def settings(self, seed=2026, fold=1, device='cpu'):
        if seed not in SEEDS or fold not in FOLDS:
            raise ValueError('Use the fixed five seeds and four canonical folds')
        if self.family in ('geometry', 'method'):
            args = self._module().settings(self.variant, fold, device)
        else:
            args = _import('scripts.experiments.J_sensor_differences.common').settings(
                'no_wash_absolute' if self.modes == 0 else 'J_two_differences', device)
        args.seed, args.fold = int(seed), int(fold)
        args.benchmark_variant = self.variant
        args.use_sensor_differences = self.sensor_differences
        if self.family == 'geometry':
            args.geometry_variant = self.variant
        elif self.family == 'method':
            args.method_variant = self.variant
        if self.family == 'memory_order':
            args.order = self.modes
        args.epochs, args.patience, args.minimum_mse_epochs = 20, 5, 5
        args.observation_warmup = self.observation_warmup
        args.aux_weight = self.auxiliary_weight
        args.selection_metric = 'engine_macro_validation_mse'
        args.output = (ROOT / 'results/five_seed_validation_benchmark' / self.variant /
                       f'seed_{seed}' / f'fold_{fold}')
        if str(device) == 'cpu':
            args.amp = False
        return args

    def setup(self, frame, washes, split, args):
        if args.seed not in SEEDS or args.fold not in FOLDS:
            raise ValueError('Unexpected benchmark seed/fold')
        groups = [set(map(str, split[k])) for k in ('fit', 'validation', 'test')]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError('FIT/VAL/TEST physical engines must be disjoint')
        args.use_sensor_differences = self.sensor_differences
        if self.family == 'geometry':
            args.geometry_variant = self.variant
        elif self.family == 'method':
            args.method_variant = self.variant
        else:
            args.variant = 'no_wash_absolute' if self.modes == 0 else 'J_two_differences'
            args.order = self.modes
        model, scaler, initialization, relative, audit = self._module().setup(
            frame, washes, split, args)
        self.audit(model)
        audit = dict(audit, benchmark_variant=self.variant,
                     native_model_module=self.module_path,
                     native_definition_module=self.definition_module_path,
                     native_data_module=self.data_module_path,
                     native_scan_kind=self.scan_kind,
                     auxiliary_class_path=self.auxiliary_class_path,
                     sensor_information=self.sensor_information)
        return model, scaler, initialization, relative, audit

    def series_for(self, frame, washes, scaler, device):
        if self.family in ('geometry', 'method'):
            return self._module().series_for(self.variant, frame, washes, scaler, device)
        if self.modes == 0:
            return _import(self.data_module_path).build_series(frame, washes, scaler, device)
        return _import(self.data_module_path).build_series(frame, washes, scaler, device)

    build_series = series_for

    def batch_chunk(self, series, engines, offset, chunk, window):
        return _import(self.data_module_path).batch_chunk(
            series, engines, offset, chunk, window)

    def model_args(self, model, args):
        """Return only native constructor arguments, independent of selector."""
        if hasattr(args, 'constructor_model_args'):
            return dict(args.constructor_model_args)
        clock = model.base.observation_clock_scale.detach().cpu().tolist()
        if self.family == 'memory_order' and self.modes > 0:
            return dict(geometry_beta=float(args.geometry_beta), clock_units=clock)
        return dict(modes=4, dropout=0., hidden_dim=int(model.base.hidden_dim),
                    depth=len(model.base.encoder.backbone.blocks),
                    geometry_beta=float(args.geometry_beta), clock_units=clock)

    def checkpoint_metadata(self, model, args):
        result = dict(benchmark_variant=self.variant, model_args=self.model_args(model, args),
                      geometry_install_seed=int(args.seed)+101,
                      gaussian_state_dimension=self.gaussian_state_dimension,
                      observation_dimension=self.observation_dimension,
                      native_scan_kind=self.scan_kind, order=self.modes,
                      use_sensor_differences=self.sensor_differences,
                      native_model_module=self.module_path)
        if self.family == 'geometry':
            result['geometry_variant'] = self.variant
        elif self.family == 'method':
            result['method_variant'] = self.variant
        for attribute in ('order_definition', 'simple_geometry_audit', 'simple_method_audit',
                          'method_control_audit', 'absolute_ablation_metadata',
                          'final_validation_information_audit', 'simple_sensor_interface'):
            if hasattr(model, attribute):
                result[attribute] = getattr(model, attribute)
        return result

    def create(self, relative, target_scale, *, install_seed=2127, model_args=None,
               absolute_initialization=None, state_dict=None, device='cpu'):
        """Construct a full native model, never an in-place global patch."""
        import torch
        if model_args is None:
            raise ValueError('Saved native constructor arguments are required')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(install_seed))
            if self.family in ('geometry', 'method'):
                model = self._module().construct(
                    relative, target_scale, self.variant, int(install_seed), model_args,
                    absolute_initialization=absolute_initialization)
            elif self.modes == 0:
                if absolute_initialization is None:
                    raise ValueError('p0 requires FIT-only absolute sensor calibration')
                base = _import('magne.joint_observation.factory').build_model(
                    relative, target_scale, device='cpu', **model_args)
                base = _import('magne.observation_stability.obs_feature_age_bounded35_model').install(base)
                base = _import('magne.observation_stability.no_wash_variance_model').install(base)
                model = _import(self.definition_module_path).install(base, absolute_initialization)
            else:
                state = state_dict
                if state is None:
                    prototype = _import('magne.joint_observation.factory').build_model(
                        relative, target_scale, device='cpu', **model_args)
                    state = prototype.state_dict()
                kwargs = {k: model_args[k] for k in ('geometry_beta', 'clock_units')}
                model = self._module().build_model(relative, target_scale, order=self.modes,
                    logit_retention=state['memory.logit_retention'],
                    logit_coupling=state['memory.logit_coupling'], device='cpu', **kwargs)
        self.audit(model)
        return model.to(device)

    install = create

    def construct(self, saved, device='cpu'):
        """Strict restore of a dictionary, including native buffers and gates."""
        import torch
        from magne.data.scaling import Scaler
        own = saved.get('benchmark_variant', saved.get('geometry_variant', saved.get('method_variant')))
        if own != self.variant:
            raise ValueError('Saved variant does not match the requested native route')
        scaler = Scaler(**saved['scaler'])
        relative = saved['relative_observation_initialization']
        absolute = saved.get('absolute_initialization', saved.get('observation_initialization'))
        if absolute is None and self.variant != 'no_gdnn' and not self.sensor_differences:
            raise ValueError('The saved FIT-only absolute sensor calibration is missing')
        seed = saved.get('geometry_install_seed', saved.get('encoder_install_seed', saved.get('seed', 2026)+101))
        model = self.create(relative, scaler.target_scale, install_seed=seed,
            model_args=saved['model_args'], absolute_initialization=absolute,
            state_dict=saved['state_dict'], device='cpu')
        model.load_state_dict(saved['state_dict'], strict=True)
        actual = model.state_dict()
        if any(not torch.equal(v, actual[k]) for k, v in saved['state_dict'].items()):
            raise AssertionError('Strict native restore changed checkpoint tensors')
        if 'parameters' in saved and sum(p.numel() for p in model.parameters()) != saved['parameters']:
            raise AssertionError('Restored parameter count changed')
        return model.to(device).eval(), scaler, saved

    restore = construct

    def audit(self, model):
        has_difference = hasattr(model, 'sensor_jump') or bool(getattr(model, 'use_sensor_compensation', False))
        if has_difference != self.sensor_differences:
            raise AssertionError('Native sensor-difference information boundary changed')
        if self.variant == 'no_gdnn':
            if hasattr(model.base, 'encoder') or hasattr(model.base, 'observation_parameters'):
                raise AssertionError('The no-GDNN ablation retained a sensor/observation route')
            if sum(p.numel() for p in model.parameters()) != 284:
                raise AssertionError('Unexpected strict no-GDNN actual width')
            return
        if self.variant == 'p_0':
            if hasattr(model, 'memory') or hasattr(model.base, 'events') or model.base.modes != 0:
                raise AssertionError('p0 retained a wash state or event writer')
            if sum(p.numel() for p in model.parameters()) != 49576:
                raise AssertionError('Unexpected p0 actual width')
            return
        if self.variant == 'volterra2':
            self._module().audit_model(model)
        if model.base.modes != self.modes or model.base.events[-1].out_features != self.modes+1:
            raise AssertionError('Native wash response width or no-variance writer changed')
        if self.variant in ('wasserstein2', 'only_d1'):
            if model.base.sensitivity.numel() != 20 or model.base.control[0].in_features != 21:
                raise AssertionError('Moment/distribution control regained a raw10 bypass')
        elif model.base.sensitivity.numel() != 10 or model.base.control[0].in_features != 11:
            raise AssertionError('Unexpected absolute/relative sensor process width')


def _specs():
    result = {}
    for v in GEOMETRY:
        corrected = v in CORRECTED_GEOMETRY
        owner = ('scripts.experiments.final_validation_benchmark.models.'+v if corrected
                 else 'scripts.experiments.geometry_simple_controls.common')
        definition = ('scripts.experiments.final_validation_benchmark.models.'+v if corrected
                      else 'scripts.experiments.geometry_simple_controls.models.'+v)
        data = owner if corrected else 'scripts.experiments.geometry_simple_controls.data'
        info = ('patch mean/std and empirical quantiles only; moment20 Gaussian/process' if v == 'wasserstein2'
                else 'patch mean/std only throughout; no raw order or quantiles' if v == 'only_d1'
                else 'ordered normalized Volterra content; absolute10 Gaussian/process; no differences' if v == 'volterra2'
                else 'native simple geometry control; absolute10 Gaussian/process; no sensor differences')
        result[v] = ModelSpec(v, 'geometry', owner, definition, data, 4, 'absolute_wash', 1,
                              20 if v in ('wasserstein2', 'only_d1') else 10, sensor_information=info)
    for v in METHODS:
        absent = v == 'no_gdnn'
        result[v] = ModelSpec(v, 'method', 'scripts.experiments.method_simple_controls.common',
            'scripts.evaluation_v2.no_sensor_model' if absent else 'scripts.experiments.method_simple_controls.models.'+v,
            'scripts.experiments.method_simple_controls.data', 4,
            'process_only' if absent else 'absolute_wash', 0 if absent else 1, 0 if absent else 10,
            observation_warmup=0 if absent else 5, auxiliary_weight=0. if absent else 1.,
            auxiliary_class_path='' if absent else METADATA_AUXILIARY,
            sensor_information='m0 and wash metadata only; no sensors/Gaussian' if absent else
            'native history encoder and absolute10 sensor Gaussian/process; no differences')
    for v in ORDERS:
        p = int(v[2:])
        result[v] = ModelSpec(v, 'memory_order',
            'scripts.experiments.J_order_study.model' if p else 'scripts.experiments.J_sensor_differences.common',
            'scripts.experiments.J_order_study.model' if p else 'scripts.experiments.J_sensor_differences.no_wash_absolute',
            'magne.joint_observation.data' if p else 'scripts.experiments.J_sensor_differences.no_wash_absolute',
            p, 'relative_wash' if p else 'absolute_no_wash', 11 if p else 1, 10, bool(p),
            auxiliary_weight=1. if p else 0., auxiliary_class_path=DIFFERENCE_AUXILIARY if p else '',
            sensor_information='GDNN+J20; relative10 Gaussian11; actual-width p memory' if p else
            'GDNN and absolute10 Gaussian; no wash, differences or reference nuisance')
    return result


REGISTRY = _specs()


def get_spec(variant):
    aliases = {'W2': 'wasserstein2', 'w2': 'wasserstein2', 'VNN': 'volterra2',
               'vnn': 'volterra2', 'D1': 'only_d1'}
    aliases.update({'p'+str(p): 'p_'+str(p) for p in (0, 1, 2, 8, 16)})
    name = aliases.get(variant, variant)
    if name not in REGISTRY:
        raise ValueError('Unknown five-seed benchmark variant: '+str(variant))
    return REGISTRY[name]
