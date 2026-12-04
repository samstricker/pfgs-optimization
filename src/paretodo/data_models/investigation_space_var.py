"""Data models for the investigation space."""

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

#: Variable types of an investigation space, as written in its JSON ("type").
VARIABLE_TYPES = ("continuous", "discrete", "categorical")


@dataclass(frozen=True)
class InvestigationSpaceVariable:
    """Representation of a variable/dimension in the investigation space.

    The variable type (:attr:`var_type`) follows from the fields: categorical
    when ``categories`` are given, discrete when a list of ``values`` is given,
    continuous otherwise. A continuous variable may still carry a
    ``discretization`` step, which the optimizer snaps candidates to.

    Parameters
    ----------
    name : str
        The name of the variable.
    min : float
        The minimum value of the variable.
    max : float
        The maximum value of the variable.
    discretization : Optional[float]
        Step of a continuous variable, by default None (no grid).
    expected_error : Optional[float]
        The expected error for the variable, by default None.
    categories : Optional[Tuple[str, ...]]
        Labels of a categorical variable, by default None (numeric variable).
        A categorical variable is handled internally as the integer codes
        ``0 .. len(categories) - 1``; use :meth:`categorical` to create one.
    values : Optional[Tuple[float, ...]]
        Allowed values of a discrete variable (sorted), by default None.
        Use :meth:`discrete` to create one; min / max are its extremes.
    """

    name: str
    min: float
    max: float
    discretization: Optional[float] = None
    expected_error: Optional[float] = None
    categories: Optional[Tuple[str, ...]] = None
    values: Optional[Tuple[float, ...]] = None

    @classmethod
    def discrete(
        cls,
        name: str,
        values: Iterable[Any],
        expected_error: Optional[float] = None,
    ) -> "InvestigationSpaceVariable":
        """Create a discrete variable that takes one of the listed numbers."""
        try:
            levels = tuple(sorted({float(v) for v in values}))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Variable '{name}': discrete values must be numbers."
            ) from exc
        if len(levels) < 2:
            raise ValueError(
                f"Variable '{name}': a discrete variable needs at least two "
                "different values."
            )
        return cls(
            name=name,
            min=levels[0],
            max=levels[-1],
            expected_error=expected_error,
            values=levels,
        )

    @classmethod
    def categorical(
        cls, name: str, categories: Iterable[Any]
    ) -> "InvestigationSpaceVariable":
        """Create a categorical variable encoded as integer codes."""
        labels = tuple(str(c).strip() for c in categories)
        return cls(
            name=name,
            min=0.0,
            max=float(len(labels) - 1),
            discretization=1.0,
            expected_error=0.0,
            categories=labels,
        )

    @property
    def var_type(self) -> str:
        """``"categorical"``, ``"discrete"`` or ``"continuous"``."""
        if self.categories is not None:
            return "categorical"
        if self.values is not None:
            return "discrete"
        return "continuous"

    @property
    def is_categorical(self) -> bool:
        """Whether the variable is categorical."""
        return self.categories is not None

    def snap(self, real: NDArray[np.float64]) -> NDArray[np.float64]:
        """Snap real values onto the variable's grid, within its bounds.

        Discrete: nearest listed value. Categorical: nearest integer code.
        Continuous: nearest multiple of ``discretization`` (if given).
        """
        real = np.asarray(real, dtype=np.float64)
        if self.values is not None:
            levels = np.asarray(self.values)
            idx = np.searchsorted(levels, real).clip(1, len(levels) - 1)
            lower, upper = levels[idx - 1], levels[idx]
            return np.where(real - lower <= upper - real, lower, upper)
        if self.discretization:
            real = np.round(real / self.discretization) * self.discretization
        return np.clip(real, self.min, self.max)

    def encode(self, values: Iterable[Any]) -> NDArray[np.float64]:
        """Map category labels to their integer codes (numeric values pass through)."""
        if self.categories is None:
            return np.asarray(values, dtype=np.float64)
        index = {c: float(i) for i, c in enumerate(self.categories)}
        codes = []
        for value in values:
            key = str(value).strip()
            if key not in index:
                raise ValueError(
                    f"Variable '{self.name}': unknown category {value!r}, "
                    f"expected one of {list(self.categories)}."
                )
            codes.append(index[key])
        return np.asarray(codes, dtype=np.float64)

    def decode(self, codes: Iterable[float]) -> NDArray[Any]:
        """Map integer codes back to category labels (numeric values pass through)."""
        if self.categories is None:
            return np.asarray(codes, dtype=np.float64)
        idx = np.clip(np.rint(np.asarray(codes, dtype=np.float64)), self.min, self.max)
        return np.asarray([self.categories[int(i)] for i in idx], dtype=object)

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise TypeError(f"Variable name must be a string, got {type(self.name)}.")
        if self.categories is not None:
            self._check_categories()
        if self.values is not None:
            self._check_values()
        if not isinstance(self.min, float):
            raise TypeError(
                f"Variable '{self.name}': min must be a number, got {type(self.min)}."
            )
        if not isinstance(self.max, float):
            raise TypeError(
                f"Variable '{self.name}': max must be a number, got {type(self.max)}."
            )
        if self.discretization is not None and not isinstance(
            self.discretization, float
        ):
            raise TypeError(
                f"Variable '{self.name}': discretization must be a number, "
                f"got {type(self.discretization)}."
            )
        if self.min >= self.max:
            raise ValueError(
                f"Variable '{self.name}': min ({self.min}) must be less than max ({self.max})."
            )
        if self.discretization is not None and self.discretization < 0:
            raise ValueError(
                f"Variable '{self.name}': discretization ({self.discretization}) must be positive."
            )
        if self.expected_error is not None:
            if not isinstance(self.expected_error, float):
                raise TypeError(
                    f"Variable '{self.name}': expected_error must be a number, "
                    f"got {type(self.expected_error)}."
                )
            if self.expected_error < 0:
                raise ValueError(
                    f"Variable '{self.name}': expected_error ({self.expected_error})"
                    "must be non-negative."
                )
            if self.expected_error >= self.max - self.min:
                raise ValueError(
                    f"Variable '{self.name}': expected_error ({self.expected_error}) "
                    f"must be less than the range (max - min = {self.max - self.min})."
                )

    def _check_values(self) -> None:
        vals = self.values or ()
        if not isinstance(vals, tuple) or not all(isinstance(v, float) for v in vals):
            raise TypeError(
                f"Variable '{self.name}': values must be a tuple of floats."
            )
        if self.categories is not None:
            raise ValueError(
                f"Variable '{self.name}': give either values or categories, not both."
            )
        if (
            len(vals) < 2
            or list(vals) != sorted(set(vals))
            or self.min != vals[0]
            or self.max != vals[-1]
            or self.discretization is not None
        ):
            raise ValueError(
                f"Variable '{self.name}': a discrete variable needs at least two "
                "sorted, unique values that set min / max and no discretization; "
                "create it with InvestigationSpaceVariable.discrete()."
            )

    def _check_categories(self) -> None:
        cats = self.categories or ()
        if not isinstance(cats, tuple) or not all(isinstance(c, str) for c in cats):
            raise TypeError(
                f"Variable '{self.name}': categories must be a tuple of strings."
            )
        if len(cats) < 2:
            raise ValueError(
                f"Variable '{self.name}': a categorical variable needs at least "
                "two categories."
            )
        if any(not c for c in cats):
            raise ValueError(f"Variable '{self.name}': a category label is empty.")
        if len(set(cats)) != len(cats):
            raise ValueError(f"Variable '{self.name}': categories must be unique.")
        if (
            self.min != 0.0
            or self.max != float(len(cats) - 1)
            or self.discretization != 1.0
            or self.expected_error not in (None, 0.0)
        ):
            raise ValueError(
                f"Variable '{self.name}': a categorical variable must have min 0, "
                "max n_categories - 1, discretization 1 and no expected error; "
                "create it with InvestigationSpaceVariable.categorical()."
            )
