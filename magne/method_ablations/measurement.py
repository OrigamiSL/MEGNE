"""Training-only GLS compression of each method's native encoded observations.

No raw-sensor, moment, quantile, or GDNN distance is supplied to the likelihood.
The 32 encoded coordinates are partitioned into ten contiguous coordinate
blocks. Each block retains its part of the full GLS sufficient direction.
Their weighted sum exactly recovers that direction in the fitted working
Gaussian model. The ten coordinates are latent measurements, not ten sensors.
"""
import numpy as np
import torch
from torch.nn import functional as F
from ..data.access import SENSORS, TARGET
from ..joint_observation.history import robust_sensors


def _features(rows, scaler, encoder, device, amp, patch=10, batch_size=256):
    values = robust_sensors(rows, scaler)[0]
    n = len(values)
    dates = rows.observation_datetime.to_numpy(dtype='datetime64[ns]')
    days = ((dates-dates[0])/np.timedelta64(1, 'D')).astype(np.float32)
    installation = rows.installation_id.to_numpy()
    starts = np.zeros(n, np.int64)
    for i in range(1, n):
        starts[i] = i if installation[i] != installation[i-1] else starts[i-1]
    positions = np.arange(n)[:, None]-patch+1+np.arange(patch)[None]
    valid = (positions >= 0) & (positions >= starts[:, None])
    index = positions.clip(0)
    sequence = (values[index]*valid[..., None]).transpose(0, 2, 1)
    ages = days[index]*valid
    encoded = []
    encoder.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            x = torch.as_tensor(sequence[start:start+batch_size], device=device)
            age = torch.as_tensor(ages[start:start+batch_size], device=device)
            mask = torch.as_tensor(valid[start:start+batch_size], device=device)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
                feature = encoder(x, age, mask)
            encoded.append(feature.float().cpu().numpy())
    out = np.concatenate(encoded).astype(np.float64)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite native-method measurement features')
    return out


def fit_observation(frame, engines, scaler, encoder, device, amp=False):
    requested = sorted(set(map(str, engines)))
    selected = frame[frame.physical_engine_id.astype(str).isin(requested)]
    differences, targets, weights, used_engines = [], [], [], []
    for engine, rows in selected.groupby('physical_engine_id', sort=True):
        rows = rows.sort_values(['observation_datetime', 'installation_id']).reset_index(drop=True)
        if len(rows) < 2:
            continue
        _, qc_valid = robust_sensors(rows, scaler)
        # Latent coordinates mix physical sensors. A partly repaired row still
        # contains new measurements; only an entirely QC-invalid current row
        # receives zero fitting weight, matching the runtime row-level gate.
        current_valid = qc_valid[1:].any(-1)
        features = _features(rows, scaler, encoder, device, amp)
        delta = (rows[TARGET].to_numpy(np.float64)[1:]-float(rows[TARGET].iloc[0]))/scaler.target_scale
        differences.append(features[1:]-features[:1])
        targets.append(delta)
        weights.append(current_valid.astype(np.float64)/max(int(current_valid.sum()), 1))
        if current_valid.any():
            used_engines.append(str(engine))
    if not differences:
        raise ValueError('No training observations for Gaussian calibration')
    df, dy = np.concatenate(differences), np.concatenate(targets)
    weight = np.concatenate(weights)
    if weight.sum() <= 0:
        raise ValueError('No QC-valid current measurements for Gaussian calibration')
    weight = weight/weight.sum()
    energy = float(weight@np.square(dy))
    h = (weight*dy)@df/energy if energy > 0 else np.zeros(df.shape[1])
    residual = df-dy[:, None]*h
    covariance = residual.T@(weight[:, None]*residual)
    covariance = (covariance+covariance.T)/2
    ridge = np.finfo(np.float64).eps*max(float(weight@np.square(df).sum(-1)), 1.)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors@((eigenvectors.T@h)/(np.maximum(eigenvalues, 0)+ridge))
    direction_scale = float(np.max(np.abs(direction)))
    if not np.isfinite(direction_scale):
        raise FloatingPointError('Nonfinite allowed-space GLS direction')
    if direction_scale > 0:
        direction = direction/direction_scale
    projection = np.zeros((10, df.shape[1]), np.float64)
    norms = []
    for j, index in enumerate(np.array_split(np.arange(df.shape[1]), 10)):
        block = direction[index]
        norm = float(np.linalg.norm(block))
        norms.append(norm)
        if norm > 0:
            projection[j, index] = block/norm
    measured = df@projection.T
    sensitivity = (weight*dy)@measured/energy if energy > 0 else np.zeros(10)
    residual = measured-dy[:, None]*sensitivity
    # Gaussian coordinates may have unrelated native encoder units. An
    # invertible TRAIN-residual RMS unit change prevents casting a highly
    # correlated covariance to float32 from destroying positive definiteness.
    # This transforms only encoded likelihood coordinates, not sensor inputs
    # or an extra moment feature branch.
    units = np.sqrt(weight@np.square(residual))
    units = np.where(units > 0, units, 1.)
    projection = projection/units[:, None]
    measured = measured/units[None]
    sensitivity = sensitivity/units
    residual = residual/units[None]
    norms = np.asarray(norms)*units
    noise = .5*residual.T@(weight[:, None]*residual)
    noise = (noise+noise.T)/2+np.eye(10)*1e-3
    recovered = measured@norms
    error = float(np.max(np.abs(recovered-df@direction)))
    if not np.allclose(recovered, df@direction, rtol=1e-7, atol=1e-7):
        raise AssertionError('Block observations did not retain the fitted sufficient direction')
    return dict(sensitivity=sensitivity.tolist(), covariance=noise.tolist(),
        measurement_spec=dict(kind='native_encoder_joint_gls_blocks', input_dim=int(df.shape[1]),
            weights=projection.tolist(), block_norms=norms.tolist(), fitting_engines=requested,
            gls_common_scale=direction_scale,
            encoded_observation_units=units.tolist(),
            unit_rule='TRAIN residual RMS; invertible encoded-coordinate scaling, no sensor-statistics branch',
            rows=len(dy), patch_size=10, sufficient_direction_max_error=error,
            positive_weight_rows=int(np.count_nonzero(weight)),
            zero_weight_all_QC_invalid_rows=int(np.count_nonzero(weight == 0)),
            contributing_engines=used_engines,
            sensor_quality_control='production robust_sensors: causal previous-valid fill beyond ten TRAIN-IQR units; first fallback is TRAIN median',
            latent_validity='current physical QC.any, shared by all latent coordinates; no initial-QC intersection',
            measurement_semantics='ten latent native-encoder coordinates; not physical sensor channels',
            raw_sensor_bypass=False, statistics_or_quantile_bypass=False,
            encoder_state_at_fit='fresh initialization, before supervised optimization'))


def set_calibration(model, initialization):
    base = model.base
    device = next(base.parameters()).device
    covariance = torch.tensor(initialization['covariance'], device=device, dtype=torch.float32)
    lower = torch.linalg.cholesky(covariance)
    diagonal = lower.diagonal()
    raw = torch.tril(lower, diagonal=-1)+torch.diag(diagonal+torch.log(-torch.expm1(-diagonal)))
    spec = initialization['measurement_spec']
    with torch.no_grad():
        base.sensitivity.copy_(torch.tensor(initialization['sensitivity'], device=device))
        base.covariance_raw.copy_(raw[base.covariance_indices[0], base.covariance_indices[1]])
        base.measurement_weights.copy_(torch.tensor(spec['weights'], device=device))
    base.measurement_spec = spec
