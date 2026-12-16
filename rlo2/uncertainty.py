"""Minimal forward-compatible stochastic boundary; deterministic phase uses Model directly.

No stochastic solver, risk approximation, or independently sampled coefficient is
silently implemented. A future problem specifies a JOINT law, what is observed,
and a transition model; the encoder receives only the agent-visible model.
"""
from dataclasses import dataclass
from typing import Protocol, Any
import numpy as np
from .model import Model
from .environment import Action, State


class JointLaw(Protocol):
    def sample(self, rng: np.random.Generator) -> Any: ...


@dataclass(frozen=True)
class InformationState:
    stage: int
    observations: tuple[Any, ...] = ()
    risk_specification: Any = None


class InformationModel(Protocol):
    def agent_view(self, information: InformationState) -> Model:
        """Known quantities plus an explicit representation of remaining uncertainty."""
        ...
    def reveal(self, information: InformationState, action: Action, realization: Any) -> InformationState: ...
    def true_model(self, realization: Any) -> Model: ...


class StochasticTransition(Protocol):
    def step(self, state: State, info: InformationState, action: Action,
             rng: np.random.Generator) -> tuple[State, InformationState]:
        """The hidden realization must never reach encoder features or agent masks."""
        ...
