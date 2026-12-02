# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""PDS-DS query parameters for all scale factors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

from cudf_polars.streaming.benchmarks.pdsds_parameters.parameter_substitutions import (
    PARAMETERS,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cudf_polars.streaming.benchmarks.pdsds_parameters.types import (
        Q1Parameters,
        Q2Parameters,
        Q3Parameters,
        Q4Parameters,
        Q5Parameters,
        Q6Parameters,
        Q7Parameters,
        Q8Parameters,
        Q9Parameters,
        Q10Parameters,
        Q11Parameters,
        Q12Parameters,
        Q13Parameters,
        Q14Parameters,
        Q15Parameters,
        Q16Parameters,
        Q17Parameters,
        Q18Parameters,
        Q19Parameters,
        Q20Parameters,
        Q21Parameters,
        Q22Parameters,
        Q23Parameters,
        Q24Parameters,
        Q25Parameters,
        Q26Parameters,
        Q27Parameters,
        Q28Parameters,
        Q29Parameters,
        Q30Parameters,
        Q31Parameters,
        Q32Parameters,
        Q33Parameters,
        Q34Parameters,
        Q35Parameters,
        Q36Parameters,
        Q37Parameters,
        Q38Parameters,
        Q39Parameters,
        Q40Parameters,
        Q41Parameters,
        Q42Parameters,
        Q43Parameters,
        Q44Parameters,
        Q45Parameters,
        Q46Parameters,
        Q47Parameters,
        Q48Parameters,
        Q49Parameters,
        Q50Parameters,
        Q51Parameters,
        Q52Parameters,
        Q53Parameters,
        Q54Parameters,
        Q55Parameters,
        Q56Parameters,
        Q57Parameters,
        Q58Parameters,
        Q59Parameters,
        Q60Parameters,
        Q61Parameters,
        Q62Parameters,
        Q63Parameters,
        Q64Parameters,
        Q65Parameters,
        Q66Parameters,
        Q67Parameters,
        Q68Parameters,
        Q69Parameters,
        Q70Parameters,
        Q71Parameters,
        Q72Parameters,
        Q73Parameters,
        Q74Parameters,
        Q75Parameters,
        Q76Parameters,
        Q77Parameters,
        Q78Parameters,
        Q79Parameters,
        Q80Parameters,
        Q81Parameters,
        Q82Parameters,
        Q83Parameters,
        Q84Parameters,
        Q85Parameters,
        Q86Parameters,
        Q87Parameters,
        Q88Parameters,
        Q89Parameters,
        Q90Parameters,
        Q91Parameters,
        Q92Parameters,
        Q93Parameters,
        Q94Parameters,
        Q95Parameters,
        Q96Parameters,
        Q97Parameters,
        Q98Parameters,
        Q99Parameters,
    )


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[1], *, qualification: bool = False
) -> Q1Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[2], *, qualification: bool = False
) -> Q2Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[3], *, qualification: bool = False
) -> Q3Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[4], *, qualification: bool = False
) -> Q4Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[5], *, qualification: bool = False
) -> Q5Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[6], *, qualification: bool = False
) -> Q6Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[7], *, qualification: bool = False
) -> Q7Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[8], *, qualification: bool = False
) -> Q8Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[9], *, qualification: bool = False
) -> Q9Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[10], *, qualification: bool = False
) -> Q10Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[11], *, qualification: bool = False
) -> Q11Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[12], *, qualification: bool = False
) -> Q12Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[13], *, qualification: bool = False
) -> Q13Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[14], *, qualification: bool = False
) -> Q14Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[15], *, qualification: bool = False
) -> Q15Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[16], *, qualification: bool = False
) -> Q16Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[17], *, qualification: bool = False
) -> Q17Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[18], *, qualification: bool = False
) -> Q18Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[19], *, qualification: bool = False
) -> Q19Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[20], *, qualification: bool = False
) -> Q20Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[21], *, qualification: bool = False
) -> Q21Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[22], *, qualification: bool = False
) -> Q22Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[23], *, qualification: bool = False
) -> Q23Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[24], *, qualification: bool = False
) -> Q24Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[25], *, qualification: bool = False
) -> Q25Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[26], *, qualification: bool = False
) -> Q26Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[27], *, qualification: bool = False
) -> Q27Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[28], *, qualification: bool = False
) -> Q28Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[29], *, qualification: bool = False
) -> Q29Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[30], *, qualification: bool = False
) -> Q30Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[31], *, qualification: bool = False
) -> Q31Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[32], *, qualification: bool = False
) -> Q32Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[33], *, qualification: bool = False
) -> Q33Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[34], *, qualification: bool = False
) -> Q34Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[35], *, qualification: bool = False
) -> Q35Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[36], *, qualification: bool = False
) -> Q36Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[37], *, qualification: bool = False
) -> Q37Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[38], *, qualification: bool = False
) -> Q38Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[39], *, qualification: bool = False
) -> Q39Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[40], *, qualification: bool = False
) -> Q40Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[41], *, qualification: bool = False
) -> Q41Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[42], *, qualification: bool = False
) -> Q42Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[43], *, qualification: bool = False
) -> Q43Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[44], *, qualification: bool = False
) -> Q44Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[45], *, qualification: bool = False
) -> Q45Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[46], *, qualification: bool = False
) -> Q46Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[47], *, qualification: bool = False
) -> Q47Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[48], *, qualification: bool = False
) -> Q48Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[49], *, qualification: bool = False
) -> Q49Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[50], *, qualification: bool = False
) -> Q50Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[51], *, qualification: bool = False
) -> Q51Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[52], *, qualification: bool = False
) -> Q52Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[53], *, qualification: bool = False
) -> Q53Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[54], *, qualification: bool = False
) -> Q54Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[55], *, qualification: bool = False
) -> Q55Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[56], *, qualification: bool = False
) -> Q56Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[57], *, qualification: bool = False
) -> Q57Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[58], *, qualification: bool = False
) -> Q58Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[59], *, qualification: bool = False
) -> Q59Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[60], *, qualification: bool = False
) -> Q60Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[61], *, qualification: bool = False
) -> Q61Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[62], *, qualification: bool = False
) -> Q62Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[63], *, qualification: bool = False
) -> Q63Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[64], *, qualification: bool = False
) -> Q64Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[65], *, qualification: bool = False
) -> Q65Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[66], *, qualification: bool = False
) -> Q66Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[67], *, qualification: bool = False
) -> Q67Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[68], *, qualification: bool = False
) -> Q68Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[69], *, qualification: bool = False
) -> Q69Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[70], *, qualification: bool = False
) -> Q70Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[71], *, qualification: bool = False
) -> Q71Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[72], *, qualification: bool = False
) -> Q72Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[73], *, qualification: bool = False
) -> Q73Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[74], *, qualification: bool = False
) -> Q74Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[75], *, qualification: bool = False
) -> Q75Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[76], *, qualification: bool = False
) -> Q76Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[77], *, qualification: bool = False
) -> Q77Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[78], *, qualification: bool = False
) -> Q78Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[79], *, qualification: bool = False
) -> Q79Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[80], *, qualification: bool = False
) -> Q80Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[81], *, qualification: bool = False
) -> Q81Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[82], *, qualification: bool = False
) -> Q82Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[83], *, qualification: bool = False
) -> Q83Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[84], *, qualification: bool = False
) -> Q84Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[85], *, qualification: bool = False
) -> Q85Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[86], *, qualification: bool = False
) -> Q86Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[87], *, qualification: bool = False
) -> Q87Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[88], *, qualification: bool = False
) -> Q88Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[89], *, qualification: bool = False
) -> Q89Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[90], *, qualification: bool = False
) -> Q90Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[91], *, qualification: bool = False
) -> Q91Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[92], *, qualification: bool = False
) -> Q92Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[93], *, qualification: bool = False
) -> Q93Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[94], *, qualification: bool = False
) -> Q94Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[95], *, qualification: bool = False
) -> Q95Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[96], *, qualification: bool = False
) -> Q96Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[97], *, qualification: bool = False
) -> Q97Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[98], *, qualification: bool = False
) -> Q98Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: Literal[99], *, qualification: bool = False
) -> Q99Parameters: ...


@overload
def load_parameters(
    scale_factor: int | str, query_id: int, *, qualification: bool = False
) -> Mapping[str, object]: ...


def load_parameters(
    scale_factor: int | str, query_id: int, *, qualification: bool = False
) -> Mapping[str, object]:
    """
    Load parameters for a specific query and scale factor.

    Parameters
    ----------
    scale_factor : int | str
        The PDS-DS scale factor (e.g., 1, 10, 100, 1000, 10000) or "qualification"
        for TPC-DS qualification parameters. Ignored if qualification=True.
    query_id : int
        The PDS-DS query number
    qualification : bool
        If True, load TPC-DS qualification parameters from specification Appendix B
        instead of randomly generated parameters for the given scale factor.

    Returns
    -------
    dict
        Dictionary of parameter names to values

    Raises
    ------
    KeyError
        If parameters are not found for the given scale factor or query ID
    """
    sf_key = "qualification" if qualification else str(scale_factor)

    try:
        scale_params = PARAMETERS["scale_factors"][sf_key]
    except KeyError as e:
        if qualification:
            msg = "No qualification parameters found"
        else:
            msg = f"No parameters found for scale factor {scale_factor}"
        raise KeyError(msg) from e

    try:
        return scale_params[str(query_id)]
    except KeyError as e:
        param_type = (
            "qualification" if qualification else f"scale factor {scale_factor}"
        )
        msg = f"No parameters found for query {query_id} at {param_type}"
        raise KeyError(msg) from e


__all__ = ["load_parameters"]
