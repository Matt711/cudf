# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Typed parameters for each PDS-DS query, one TypedDict per query."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class Q41Rule(TypedDict):
    """One rule of PDS-DS query 41."""

    category: str
    colors: list[str]
    sizes: list[str]
    units: list[str]


class Q48Demographic(TypedDict):
    """One demographic group of PDS-DS query 48."""

    education_status: str
    marital_status: str
    price_max: float
    price_min: float


class Q48Geography(TypedDict):
    """One geography group of PDS-DS query 48."""

    profit_max: int
    profit_min: int
    states: list[str]


class Q1Parameters(TypedDict):
    """Parameters of PDS-DS query 1."""

    county: NotRequired[int]
    state: str
    year: int
    agg_field: str


class Q2Parameters(TypedDict):
    """Parameters of PDS-DS query 2."""

    year: int


class Q3Parameters(TypedDict):
    """Parameters of PDS-DS query 3."""

    aggc: str
    month: int
    manufact: int


class Q4Parameters(TypedDict):
    """Parameters of PDS-DS query 4."""

    year: int
    select_one: str


class Q5Parameters(TypedDict):
    """Parameters of PDS-DS query 5."""

    year: int
    sales_date: str


class Q6Parameters(TypedDict):
    """Parameters of PDS-DS query 6."""

    year: int
    month: int


class Q7Parameters(TypedDict):
    """Parameters of PDS-DS query 7."""

    gender: str
    marital_status: str
    education_status: str
    promo_channel: str
    year: int


class Q8Parameters(TypedDict):
    """Parameters of PDS-DS query 8."""

    year: int
    qoy: int
    zip_codes: list[str]


class Q9Parameters(TypedDict):
    """Parameters of PDS-DS query 9."""

    aggcthen: str
    aggcelse: str
    rc: list[int]


class Q10Parameters(TypedDict):
    """Parameters of PDS-DS query 10."""

    county: list[str]
    month: int
    year: int


class Q11Parameters(TypedDict):
    """Parameters of PDS-DS query 11."""

    year: int
    select_one: str


class Q12Parameters(TypedDict):
    """Parameters of PDS-DS query 12."""

    sdate: str
    year: int
    category: list[str]


class Q13Parameters(TypedDict):
    """Parameters of PDS-DS query 13."""

    ms: list[str]
    es: list[str]
    state: list[str]


class Q14Parameters(TypedDict):
    """Parameters of PDS-DS query 14."""

    year: int
    day: int


class Q15Parameters(TypedDict):
    """Parameters of PDS-DS query 15."""

    year: int
    qoy: int


class Q16Parameters(TypedDict):
    """Parameters of PDS-DS query 16."""

    year: int
    month: int
    state: str
    county: list[str]


class Q17Parameters(TypedDict):
    """Parameters of PDS-DS query 17."""

    year: int


class Q18Parameters(TypedDict):
    """Parameters of PDS-DS query 18."""

    year: int
    month: list[int]
    state: list[str]
    es: str
    gen: str


class Q19Parameters(TypedDict):
    """Parameters of PDS-DS query 19."""

    year: int
    month: int
    manager: int


class Q20Parameters(TypedDict):
    """Parameters of PDS-DS query 20."""

    sdate: str
    year: int
    category: list[str]


class Q21Parameters(TypedDict):
    """Parameters of PDS-DS query 21."""

    sales_date: str
    year: int


class Q22Parameters(TypedDict):
    """Parameters of PDS-DS query 22."""

    dms: int


class Q23Parameters(TypedDict):
    """Parameters of PDS-DS query 23."""

    year: int
    month: int


class Q24Parameters(TypedDict):
    """Parameters of PDS-DS query 24."""

    market: int
    color: list[str]
    amountone: str


class Q25Parameters(TypedDict):
    """Parameters of PDS-DS query 25."""

    year: int
    agg: str


class Q26Parameters(TypedDict):
    """Parameters of PDS-DS query 26."""

    year: int
    gen: str
    ms: str
    es: str


class Q27Parameters(TypedDict):
    """Parameters of PDS-DS query 27."""

    year: int
    gen: str
    ms: str
    es: str
    state: list[str]


class Q28Parameters(TypedDict):
    """Parameters of PDS-DS query 28."""

    listprice: list[int]
    couponamt: list[int]
    wholesalecost: list[int]


class Q29Parameters(TypedDict):
    """Parameters of PDS-DS query 29."""

    year: int
    month: int
    agg: str


class Q30Parameters(TypedDict):
    """Parameters of PDS-DS query 30."""

    year: int
    state: str


class Q31Parameters(TypedDict):
    """Parameters of PDS-DS query 31."""

    year: int
    agg: str


class Q32Parameters(TypedDict):
    """Parameters of PDS-DS query 32."""

    imid: int
    csdate: str
    year: int


class Q33Parameters(TypedDict):
    """Parameters of PDS-DS query 33."""

    year: int
    month: int
    gmt: float
    category: str


class Q34Parameters(TypedDict):
    """Parameters of PDS-DS query 34."""

    year: int
    bpone: str
    bptwo: str
    county: list[str]


class Q35Parameters(TypedDict):
    """Parameters of PDS-DS query 35."""

    year: int
    aggone: str
    aggtwo: str
    aggthree: str


class Q36Parameters(TypedDict):
    """Parameters of PDS-DS query 36."""

    year: int
    state: list[str]


class Q37Parameters(TypedDict):
    """Parameters of PDS-DS query 37."""

    price: int
    manufact: list[int]
    invdate: str


class Q38Parameters(TypedDict):
    """Parameters of PDS-DS query 38."""

    dms: int


class Q39Parameters(TypedDict):
    """Parameters of PDS-DS query 39."""

    year: int
    month: int


class Q40Parameters(TypedDict):
    """Parameters of PDS-DS query 40."""

    sales_date: str
    year: int


class Q41Parameters(TypedDict):
    """Parameters of PDS-DS query 41."""

    manufact: int
    rules: list[Q41Rule]


class Q42Parameters(TypedDict):
    """Parameters of PDS-DS query 42."""

    year: int
    month: int


class Q43Parameters(TypedDict):
    """Parameters of PDS-DS query 43."""

    year: int
    gmt: float


class Q44Parameters(TypedDict):
    """Parameters of PDS-DS query 44."""

    store_sk: int


class Q45Parameters(TypedDict):
    """Parameters of PDS-DS query 45."""

    year: int
    qoy: int
    zip_codes: list[str]
    item_sks: list[int]


class Q46Parameters(TypedDict):
    """Parameters of PDS-DS query 46."""

    year: int
    hd_dep_count: int
    hd_vehicle_count: int
    cities: list[str]


class Q47Parameters(TypedDict):
    """Parameters of PDS-DS query 47."""

    year: int


class Q48Parameters(TypedDict):
    """Parameters of PDS-DS query 48."""

    year: int
    demographics: list[Q48Demographic]
    geography: list[Q48Geography]


class Q49Parameters(TypedDict):
    """Parameters of PDS-DS query 49."""

    year: int
    month: int


class Q50Parameters(TypedDict):
    """Parameters of PDS-DS query 50."""

    year: int
    month: int


class Q51Parameters(TypedDict):
    """Parameters of PDS-DS query 51."""

    dms: int


class Q52Parameters(TypedDict):
    """Parameters of PDS-DS query 52."""

    manager_id: int
    month: int
    year: int


class Q53Parameters(TypedDict):
    """Parameters of PDS-DS query 53."""

    dms: int
    categories1: list[str]
    classes1: list[str]
    brands1: list[str]
    categories2: list[str]
    classes2: list[str]
    brands2: list[str]


Q54Parameters = TypedDict(
    "Q54Parameters", {"category": str, "class": str, "month": int, "year": int}
)


class Q55Parameters(TypedDict):
    """Parameters of PDS-DS query 55."""

    manager_id: int
    month: int
    year: int


class Q56Parameters(TypedDict):
    """Parameters of PDS-DS query 56."""

    colors: list[str]
    year: int
    month: int
    gmt_offset: float


class Q57Parameters(TypedDict):
    """Parameters of PDS-DS query 57."""

    year: int


class Q58Parameters(TypedDict):
    """Parameters of PDS-DS query 58."""

    sales_date: str


class Q59Parameters(TypedDict):
    """Parameters of PDS-DS query 59."""

    dms: int


class Q60Parameters(TypedDict):
    """Parameters of PDS-DS query 60."""

    category: str
    year: int
    month: int
    gmt_offset: float


class Q61Parameters(TypedDict):
    """Parameters of PDS-DS query 61."""

    gmt_offset: float
    category: str
    year: int
    month: int


class Q62Parameters(TypedDict):
    """Parameters of PDS-DS query 62."""

    dms: int


class Q63Parameters(TypedDict):
    """Parameters of PDS-DS query 63."""

    dms: int


class Q64Parameters(TypedDict):
    """Parameters of PDS-DS query 64."""

    year: int
    price: int
    colors: list[str]


class Q65Parameters(TypedDict):
    """Parameters of PDS-DS query 65."""

    dms: int


class Q66Parameters(TypedDict):
    """Parameters of PDS-DS query 66."""

    year: int
    time_one: int
    smc: list[str]
    sales_one: str
    net_one: str
    sales_two: str
    net_two: str


class Q67Parameters(TypedDict):
    """Parameters of PDS-DS query 67."""

    dms: int


class Q68Parameters(TypedDict):
    """Parameters of PDS-DS query 68."""

    year: int
    dep_cnt: int
    veh_cnt: int
    city_a: str
    city_b: str


class Q69Parameters(TypedDict):
    """Parameters of PDS-DS query 69."""

    year: int
    month: int
    states: list[str]


class Q70Parameters(TypedDict):
    """Parameters of PDS-DS query 70."""

    dms: int


class Q71Parameters(TypedDict):
    """Parameters of PDS-DS query 71."""

    year: int
    month: int
    manager: int


class Q72Parameters(TypedDict):
    """Parameters of PDS-DS query 72."""

    year: int
    bp: str
    ms: str


class Q73Parameters(TypedDict):
    """Parameters of PDS-DS query 73."""

    dom: list[int]
    bp: list[str]
    year: int
    counties: list[str]


class Q74Parameters(TypedDict):
    """Parameters of PDS-DS query 74."""

    year: int


class Q75Parameters(TypedDict):
    """Parameters of PDS-DS query 75."""

    category: str
    year: int


class Q76Parameters(TypedDict):
    """Parameters of PDS-DS query 76."""

    nullcol_ss: str
    nullcol_ws: str
    nullcol_cs: str


class Q77Parameters(TypedDict):
    """Parameters of PDS-DS query 77."""

    sdate: str


class Q78Parameters(TypedDict):
    """Parameters of PDS-DS query 78."""

    year: int


class Q79Parameters(TypedDict):
    """Parameters of PDS-DS query 79."""

    dep_cnt: int
    dow: int
    year: int
    emp_min: int
    emp_max: int


class Q80Parameters(TypedDict):
    """Parameters of PDS-DS query 80."""

    sdate: str


class Q81Parameters(TypedDict):
    """Parameters of PDS-DS query 81."""

    state: str


class Q82Parameters(TypedDict):
    """Parameters of PDS-DS query 82."""

    price: int
    sdate: str
    manufact: list[int]
    inv_min: int
    inv_max: int


class Q83Parameters(TypedDict):
    """Parameters of PDS-DS query 83."""

    dates: list[str]


class Q84Parameters(TypedDict):
    """Parameters of PDS-DS query 84."""

    city: str
    income: int


class Q85Parameters(TypedDict):
    """Parameters of PDS-DS query 85."""

    year: int
    ms: list[str]
    es: list[str]
    price_ranges: list[list[float]]
    states: list[str]
    np_min: int
    np_max: int


class Q86Parameters(TypedDict):
    """Parameters of PDS-DS query 86."""

    d_month_seq: int


class Q87Parameters(TypedDict):
    """Parameters of PDS-DS query 87."""

    d_month_seq: int


class Q88Parameters(TypedDict):
    """Parameters of PDS-DS query 88."""

    s_store_name: str
    hd_dep_count1: int
    hd_dep_count2: int
    hd_dep_count3: int


class Q89Parameters(TypedDict):
    """Parameters of PDS-DS query 89."""

    year: int
    category1: list[str]
    class1: list[str]
    category2: list[str]
    class2: list[str]


class Q90Parameters(TypedDict):
    """Parameters of PDS-DS query 90."""

    am_hour: int
    pm_hour: int
    hd_dep_count: int
    wp_char_count_min: int
    wp_char_count_max: int


class Q91Parameters(TypedDict):
    """Parameters of PDS-DS query 91."""

    year: int
    month: int
    marital_status1: str
    education_status1: str
    marital_status2: str
    education_status2: str
    hd_buy_potential: str
    ca_gmt_offset: int


class Q92Parameters(TypedDict):
    """Parameters of PDS-DS query 92."""

    manufact_id: int
    date: str


class Q93Parameters(TypedDict):
    """Parameters of PDS-DS query 93."""

    reason_desc: str


class Q94Parameters(TypedDict):
    """Parameters of PDS-DS query 94."""

    date: str
    state: str
    web_company_name: str


class Q95Parameters(TypedDict):
    """Parameters of PDS-DS query 95."""

    date: str
    state: str
    web_company_name: str


class Q96Parameters(TypedDict):
    """Parameters of PDS-DS query 96."""

    t_hour: int
    t_minute: int
    hd_dep_count: int
    s_store_name: str


class Q97Parameters(TypedDict):
    """Parameters of PDS-DS query 97."""

    d_month_seq: int


class Q98Parameters(TypedDict):
    """Parameters of PDS-DS query 98."""

    categories: list[str]
    date: str


class Q99Parameters(TypedDict):
    """Parameters of PDS-DS query 99."""

    d_month_seq: int
