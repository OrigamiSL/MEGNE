"""Retained 80D observation condition with training-only fitted time units."""
from .model import JointWashFilter
from .data import fit_observation
from .clocks import fit_observation_clock_units
from .initialization import initialize_model


def build_model(initialization, target_scale, device='cpu', modes=4, dropout=0., hidden_dim=32, depth=3, geometry_beta=.5, clock_units=None):
    if modes != 4:
        raise ValueError('The retained model has four memory coordinates')
    if clock_units is None:
        raise ValueError('The retained model requires two fitted observation clock units')
    return JointWashFilter(initialization, target_scale, geometry_beta, hidden_dim, depth, dropout, clock_units).to(device)


def create_model(frame, engines, scaler, args):
    initialization = fit_observation(frame, engines, scaler)
    units = fit_observation_clock_units(frame, engines)
    return initialize_model(initialization, scaler.target_scale, args, clock_units=units), initialization
