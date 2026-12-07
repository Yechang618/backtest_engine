*** 核心逻辑 ***
该策略基于不同的ML子模型（主要为LightGBM以及XGBoost两种树模型）的股票收益率预测，对股票进行打分排名，然后依照排名来调整仓位。 

依照对训练集（2015-06-01至2024-12-31）的月收益率方差的观察（见Figure_1_vol），发现不同行业板块的月收益率方差展现出较大的一致性，所以全行业/全股票的月收益率方差可能能作为一种描述市场状态的指标。选择月收益率的方差的理由是， 当市场处在单边行情时， 月收益率方差应该较小； 反之， 若市场处在波动行情时， 月收益率方差应该会较大。 考虑到在不同的市场环境（比如单边和震荡）下， 影响收益率的因子可能存在较大变化， 所以我们在训练子模型时采用了代表了不同市场状态的训练/验证子集。 这些训练/验证子集的划分方式包括：

** 依照时间段划分训练/验证集 (后缀为 "_22", "_23", "_24") **
* 划分方式如下：
'22': Training, '2015-06-01' to '2022-05-31'的全部数据. Validating, '2022-06-01' to '2024-08-31'的全部数据.
'23': Training, '2015-06-01' to '2023-05-31'的全部数据. Validating,  '2023-06-01' to '2024-08-31'的全部数据.
'24': Training, '2015-06-01' to '2024-08-31'的全部数据. No validating.

** 依照全股票的收益率月方差划分训练/验证集（后缀为 "_low", "_mid", "_high"）**
* 划分方式如下：
用 '2015-06' to '2024-12'的数据计算出全股票收益率的月方差百分位, p30和p70. 注意p30和p70由训练集数据计算， 与验证集数据无关.
'low': Training, '2015-06' to '2024-12' 中, 全股票收益率的月方差小于或等于p30的月份的数据. Validating, '2025-01-01' to '2026-03-31' 中, 全股票收益率的月方差小于或等于p30的月份.
'mid': Training, '2015-06' to '2024-12' 中, 全股票收益率的月方差大于p30且小于或等于p70的月份的数据. Validating, '2025-01-01' to '2026-03-31' 中, 全股票收益率的月方差大于p30且小于或等于p70的月份的数据. 
'high': Training, '2015-06' to '2024-12' 中, 全股票收益率的月方差大于p70的月份的数据. Validating, '2025-01-01' to '2026-03-31' 中, 全股票收益率的月方差大于p70的月份的数据. 
* 依照每周的全股票收益率方差划分训练/验证集，后缀为 "_wLow", "_wMid", "_wHigh"， 训练/验证集的时间段划分同上。

** 依照多因子聚类的方式，划分训练/验证集（后缀为 "_c1.0", "_c2.0", "_c3.0"） **
除去月收益率的方差（下称波动率Volatility）外， 还有如下3个可能与市场状态有关的因子也被列入了考虑：
换手率（Turnover）：日均换手率 (S_DQ_VOLUME / S_DQ_CAPITAL) 的全市场均值； 
成交额 (Amount): 当月全市场总成交额； 
流通市值 (Market Cap): 当月最后一个交易日的全市场总流通市值。
* 划分方式如下：
采用K-Means把训练集（2024-12以前全部数据）聚类为3类，然后画出训练集和验证集（2025-01至2026-03）的聚类结果图（Figure_2_clusters3）。由该图可知， 如果用这4个因子来区分市场状态，在cluster = 3的情况下， 三个类（紫绿黄）的重叠区域不多，也就是说能获得较为明显的区分效果。 因此，比起采用波动率这单一因子， 也可以采用该4因子聚类器对训练集/验证集进行划分。 训练集/验证集进行划分后， 采用同样的训练、验证，样本外测试（回测）来进行检验。

*** 子模型之间的独立性分析 ***
在训练集（2024-12以前）、验证集（2025-01至2026-03）、样本外测试集（2026-04至2026-10）上， 分别计算各子模型的收益率预测值的相关性矩阵， 见Figure_3, Figure_4, Figure_5。 可见子模型彼此间的相关性总体上都不高， 大部分情况下低于0.25， 即这些子模型相互之间存在一定的独立性。


*** 样本外回测 ***
这个版本的回测更新了基于不同调仓日（周一到周五）的平均结果（假定本金等分为五份）； 以及尝试了用最优夏普比率的方式来优化动态模型中子模型的权重； 最后分析了各个子模型在训练集（2015-06 至 2024-12）、验证集（2025-01 至 2026-03）， 以及测试集（2026-04 至今）的股票收益率评估值的相关性。

** 收益指标 **
按照 market_base_with_industry_20150101_{Date}.parquet 文件的 S_DQ_ADJCLOSE 来计算标的物价格

*** 模型使用的特征数量 ***
需要训练的模型为：ElasticNet, LightGBM, XGBoost。 训练指标为未来5天的总收益率，由S_DQ_ADJCLOSE计算。

** 树模型的子模型 **
其中树模型, LightGBM (LGBM) 以及 XGBoost (XGB) 依照不同的训练/验证集进行细分。

模型使用的特征为242个 (不含'MASK', 'FLAG', 'RATE', 'DATA_SOURCE')， 从 model_ready_panel_selected_fin_ind_pv_adj_masks_rebuild_20150105_{Date}.parquet 获得。 具体如下：

* 全部242个特征 *
 ['Breadth_global', 'Breadth_industry', 'PV_ADJ_OPEN_TO_PREVCLOSE_RET_MKT_Z', 'PV_ADJ_HIGH_TO_PREVCLOSE_RET_MKT_Z', 'PV_ADJ_LOW_TO_PREVCLOSE_RET_MKT_Z', 'PV_ADJ_CLOSE_RET_1D_MKT_Z', 'PV_ADJ_INTRADAY_RET_MKT_Z', 'PV_ADJ_HIGH_LOW_RANGE_MKT_Z', 'PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z', 'PV_STOPPING_RET_FROM_PRECLOSE_MKT_Z', 'PV_VOLUME_LOG_MKT_Z', 'PV_AMOUNT_LOG_MKT_Z', 'PV_CAPITAL_LOG_MKT_Z', 'PV_ADJ_OPEN_TO_CLOSE_RET_MKT_Z', 'PV_ADJ_HIGH_TO_CLOSE_RET_MKT_Z', 'PV_ADJ_LOW_TO_CLOSE_RET_MKT_Z', 'S_DQ_ADJCLOSE_MKT_Z', 'DAYS_SINCE_UPDATE_BS_MKT_Z', 'DAYS_SINCE_UPDATE_CF_MKT_Z', 'DAYS_SINCE_UPDATE_IC_MKT_Z', 'ANCHOR_AGE_MKT_Z', 'DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z', 'DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z', 'ACCT_PAYABLE_BS_IND_Z', 'ACCT_RCV_BS_IND_Z', 'BONDS_PAYABLE_BS_IND_Z', 'BORROW_CENTRAL_BANK_BS_IND_Z', 'CAP_RSRV_BS_IND_Z', 'DEFERRED_TAX_ASSETS_BS_IND_Z', 'DEFERRED_TAX_LIAB_BS_IND_Z', 'DVD_PAYABLE_BS_IND_Z', 'EMPL_BEN_PAYABLE_BS_IND_Z', 'FIX_ASSETS_BS_IND_Z', 'FIX_ASSETS_DISP_BS_IND_Z', 'GOODWILL_BS_IND_Z', 'INT_PAYABLE_BS_IND_Z', 'INT_RCV_BS_IND_Z', 'INVENTORIES_BS_IND_Z', 'LOANS_OTH_BANKS_BS_IND_Z', 'LONG_TERM_EQY_INVEST_BS_IND_Z', 'LT_BORROW_BS_IND_Z', 'MINORITY_INT_BS_IND_Z', 'MONETARY_CAP_BS_IND_Z', 'NON_CUR_LIAB_DUE_WITHIN_1Y_BS_IND_Z', 'NOTES_PAYABLE_BS_IND_Z', 'OIL_AND_NATURAL_GAS_ASSETS_BS_IND_Z', 'OTH_CUR_ASSETS_BS_IND_Z', 'OTH_CUR_LIAB_BS_IND_Z', 'OTH_NON_CUR_ASSETS_BS_IND_Z', 'OTH_NON_CUR_LIAB_BS_IND_Z', 'OTH_PAYABLE_BS_IND_Z', 'PRODUCTIVE_BIO_ASSETS_BS_IND_Z', 'PROV_NOM_RISKS_BS_IND_Z', 'ST_BONDS_PAYABLE_BS_IND_Z', 'ST_BORROW_BS_IND_Z', 'SURPLUS_RSRV_BS_IND_Z', 'TAXES_SURCHARGES_PAYABLE_BS_IND_Z', 'TOT_ASSETS_BS_IND_Z', 'TOT_CUR_LIAB_BS_IND_Z', 'TOT_LIAB_BS_IND_Z', 'TOT_LIAB_SHRHLDR_EQY_BS_IND_Z', 'TOT_NON_CUR_LIAB_BS_IND_Z', 'TOT_SHRHLDR_EQY_EXCL_MIN_INT_BS_IND_Z', 'TOT_SHRHLDR_EQY_INCL_MIN_INT_BS_IND_Z', 'TRADABLE_FIN_LIAB_BS_IND_Z', 'UNDISTRIBUTED_PROFIT_BS_IND_Z', 'AMORT_INTANG_ASSETS_CF_IND_Z', 'AMORT_LT_DEFERRED_EXP_CF_IND_Z', 'CASH_CASH_EQU_BEG_PERIOD_CF_IND_Z', 'CASH_CASH_EQU_END_PERIOD_CF_IND_Z', 'CASH_PAY_ACQ_CONST_FIOLTA_CF_IND_Z', 'CASH_PAY_BEH_EMPL_CF_IND_Z', 'CASH_PAY_DIST_DPCP_INT_EXP_CF_IND_Z', 'CASH_PAY_GOODS_PURCH_SERV_REC_CF_IND_Z', 'CASH_PREPAY_AMT_BORR_CF_IND_Z', 'CASH_RECP_BORROW_CF_IND_Z', 'CASH_RECP_CAP_CONTRIB_CF_IND_Z', 'CASH_RECP_DISP_WITHDRWL_INVEST_CF_IND_Z', 'CASH_RECP_RETURN_INVEST_CF_IND_Z', 'CASH_RECP_SG_AND_RS_CF_IND_Z', 'DEPR_FA_COGA_DPBA_CF_IND_Z', 'EFF_FX_FLU_CASH_CF_IND_Z', 'END_BAL_CASH_CF_IND_Z', 'IM_NET_CASH_FLOWS_OPER_ACT_CF_IND_Z', 'IM_NET_INCR_CASH_CASH_EQU_CF_IND_Z', 'LESS_BEG_BAL_CASH_CF_IND_Z', 'LESS_BEG_BAL_CASH_EQU_CF_IND_Z', 'NET_CASH_FLOWS_FNC_ACT_CF_IND_Z', 'NET_CASH_FLOWS_INV_ACT_CF_IND_Z', 'NET_CASH_FLOWS_OPER_ACT_CF_IND_Z', 'NET_INCR_CASH_CASH_EQU_CF_IND_Z', 'OTHER_CASH_PAY_RAL_FNC_ACT_CF_IND_Z', 'OTHER_CASH_PAY_RAL_OPER_ACT_CF_IND_Z', 'OTHER_CASH_RECP_RAL_FNC_ACT_CF_IND_Z', 'OTHER_CASH_RECP_RAL_INV_ACT_CF_IND_Z', 'OTHER_CASH_RECP_RAL_OPER_ACT_CF_IND_Z', 'PLUS_END_BAL_CASH_EQU_CF_IND_Z', 'STOT_CASH_INFLOWS_FNC_ACT_CF_IND_Z', 'STOT_CASH_INFLOWS_INV_ACT_CF_IND_Z', 'STOT_CASH_INFLOWS_OPER_ACT_CF_IND_Z', 'STOT_CASH_OUTFLOWS_FNC_ACT_CF_IND_Z', 'STOT_CASH_OUTFLOWS_INV_ACT_CF_IND_Z', 'STOT_CASH_OUTFLOWS_OPER_ACT_CF_IND_Z', 'INT_INC_IC_IND_Z', 'LESS_FIN_EXP_IC_IND_Z', 'LESS_GERL_ADMIN_EXP_IC_IND_Z', 'LESS_OPER_COST_IC_IND_Z', 'LESS_SELLING_DIST_EXP_IC_IND_Z', 'LESS_TAXES_SURCHARGES_OPS_IC_IND_Z', 'MINORITY_INT_INC_IC_IND_Z', 'NET_PROFIT_EXCL_MIN_INT_INC_IC_IND_Z', 'NET_PROFIT_INCL_MIN_INT_INC_IC_IND_Z', 'OPER_PROFIT_IC_IND_Z', 'OPER_REV_IC_IND_Z', 'RD_EXPENSE_IC_IND_Z', 'TOT_OPER_REV_IC_IND_Z', 'TOT_PROFIT_IC_IND_Z', 'INTEREST_BEARING_LIAB_IND_Z', 'AVG_INVENTORIES_IND_Z', 'AVG_ACCT_RCV_IND_Z', 'AVG_EQUITY_IND_Z', 'AVG_MONETARY_CAP_IND_Z', 'NET_PROFIT_TTM_IND_Z', 'TOT_OPER_REV_TTM_IND_Z', 'LESS_OPER_COST_TTM_IND_Z', 'TOT_OPER_REV_TTM_LAG_3Y_IND_Z', 'NET_CASH_FLOWS_OPER_ACT_TTM_IND_Z', 'CASH_PAY_ACQ_CONST_FIOLTA_TTM_IND_Z', 'DEPR_FA_COGA_DPBA_TTM_IND_Z', 'AMORT_INTANG_ASSETS_TTM_IND_Z', 'AMORT_LT_DEFERRED_EXP_TTM_IND_Z', 'S_FA_EPS_BASIC_IC_IND_Z', 'S_FA_EPS_DILUTED_IC_IND_Z', 'EPS_SINGLE_Q_IND_Z', 'INVENTORY_TURNOVER_IND_Z', 'ROE_TTM_IND_Z', 'AR_TURNOVER_IND_Z', 'CAPEX_TO_DA_IND_Z', 'CASHFLOW_RATIO_IND_Z', 'INTEREST_BEARING_LIAB_RATIO_IND_Z', 'TOT_OPER_REV_3Y_GROWTH_IND_Z', 'EQUITY_MULTIPLIER_IND_Z', 'OCF_TO_INTEREST_BEARING_DEBT_IND_Z', 'CASH_TURNOVER_IND_Z', 'PE_TTM_IND_Z', 'PS_TTM_IND_Z', 'PPO_RAW_MKT_Z', 'PPO_SIGNAL_MKT_Z', 'PPO_HIST_MKT_Z', 'ADX_14_MKT_Z', 'PLUS_DI_14_MKT_Z', 'MINUS_DI_14_MKT_Z', 'AROON_UP_25_MKT_Z', 'AROON_DOWN_25_MKT_Z', 'AROON_OSC_25_MKT_Z', 'KAMA_GAP_MKT_Z', 'KAMA_SLOPE_MKT_Z', 'MFI_14_MKT_Z', 'OBV_REL_MKT_Z', 'CMF_20_MKT_Z', 'FORCE_RAW_MKT_Z', 'FORCE_EMA_2_MKT_Z', 'FORCE_LOG_TANH_MKT_Z', 'DC_POSITION_20_MKT_Z', 'DC_WIDTH_20_MKT_Z', 'IFT_RSI_14_MKT_Z', 'DEMARKER_14_MKT_Z', 'ADTM_23_MKT_Z', 'RVI_10_MKT_Z', 'RVI_SIGNAL_10_4_MKT_Z', 'FISHER_10_MKT_Z', 'FISHER_SIGNAL_10_MKT_Z', 'UO_7_14_28_MKT_Z', 'WT1_10_21_MKT_Z', 'WT2_10_21_MKT_Z', 'WT_SPREAD_MKT_Z', 'CMO_14_MKT_Z', 'ROC_5_MKT_Z', 'ROC_10_MKT_Z', 'ROC_20_MKT_Z', 'NATR_14_MKT_Z', 'GK_VOL_20_MKT_Z', 'STD_20_MKT_Z', 'VHF_28_MKT_Z', 'VOSC_14_28_MKT_Z', 'VOL_Z_20_MKT_Z', 'POC_GAP_20_MKT_Z', 'TURNOVER_SHARE_OF_MARKET_MKT_Z', 'TURNOVER_SHARE_OF_INDUSTRY_MKT_Z', 'ULCER_INDEX_14_MKT_Z', 'CHOP_14_MKT_Z', 'MASS_25_MKT_Z', 'SUPER_TREND_DISTANCE_MKT_Z', 'BBW_20_MKT_Z', 'PCT_B_20_MKT_Z', 'CCI_20_MKT_Z', 'CCI_TANH_20_MKT_Z', 'INV_WR_14_MKT_Z', 'INV_WR_14_EMA3_MKT_Z', 'CRSI_RSI3_MKT_Z', 'CRSI_STREAK_RSI2_MKT_Z', 'CRSI_RETURN_PCT_RANK100_MKT_Z', 'PVT_REL_20_MKT_Z', 'CLV_MKT_Z', 'CLV_EMA_5_MKT_Z', 'PSY_12_MKT_Z', 'SMR_12_MKT_Z', 'AR_LOG_MKT_Z', 'BR_LOG_MKT_Z', 'ARBR_SPREAD_MKT_Z', 'CR_26_MKT_Z', 'CR_MA_5_MKT_Z', 'CR_MA_10_MKT_Z', 'ANCHOR_VWAP_GAP_MKT_Z', 'STOCH_RSI_MKT_Z', 'STOCH_RSI_K_MKT_Z', 'STOCH_RSI_D_MKT_Z', 'GMMA_LONG_DISPERSION_MKT_Z', 'STC_10_23_50_MKT_Z', 'SRMI_12_MKT_Z', 'TAPI_MKT_Z', 'TAPI_MA_5_MKT_Z', 'VWAP_DIVERGENCE_MKT_Z', 'VWAP_Z_MKT_Z', 'VR_26_MKT_Z', 'VSTD_20_MKT_Z', 'VCI_20_60_MKT_Z', 'COPPOCK_MKT_Z', 'BOTTOM_BUILD_B_5_MKT_Z', 'BOTTOM_BUILD_D_10_MKT_Z', 'MRS_52_MKT_Z', 'MRS_40_MKT_Z', 'CONDITIONAL_STRENGTH_MKT_Z', 'ASI_MKT_Z', 'MASS_EFF_MKT_Z', 'REL_RET_INDUSTRY_MKT_Z', 'MOMENTUM_Z_MKT_Z', 'TREND_STRENGTH_MKT_Z', 'PP_GAP_MKT_Z', 'R1_GAP_MKT_Z', 'S1_GAP_MKT_Z', 'PVT_DIVERGENCE_20_MKT_Z']

* 由消融实验选择的特征 *
后缀为 "_ablation" 的模型使用如下筛选后的因子 (SHAP > 0.001) 进行训练。依照回测结果，进行特征选择后的 '_ablation' 模型基本上在样本外回测时，收益率表现均无优势。 所以该部分可以作为了解不同子模型的活跃因子的参考材料。 
    "LGBM_22": [
        "Breadth_global",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z"
    ],
    "LGBM_23": [
        "Breadth_global",
        "STC_10_23_50_MKT_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z"
    ],
    "LGBM_24": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "PSY_12_MKT_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "SMR_12_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "CR_MA_10_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "KAMA_SLOPE_MKT_Z",
        "FORCE_EMA_2_MKT_Z",
        "Breadth_industry",
        "PVT_REL_20_MKT_Z"
    ],
    "XGB_22": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "IFT_RSI_14_MKT_Z",
        "CR_MA_10_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "CR_MA_5_MKT_Z",
        "KAMA_SLOPE_MKT_Z",
        "FORCE_EMA_2_MKT_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "PSY_12_MKT_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z",
        "PV_STOPPING_RET_FROM_PRECLOSE_MKT_Z",
        "AROON_UP_25_MKT_Z",
        "DAYS_SINCE_UPDATE_CF_MKT_Z",
        "NOTES_PAYABLE_BS_IND_Z",
        "CMO_14_MKT_Z",
        "PLUS_END_BAL_CASH_EQU_CF_IND_Z"
    ],
    "XGB_23": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "STC_10_23_50_MKT_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "KAMA_SLOPE_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "CR_MA_10_MKT_Z",
        "CR_MA_5_MKT_Z",
        "CMO_14_MKT_Z",
        "FORCE_EMA_2_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PSY_12_MKT_Z"
    ],
    "XGB_24": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "KAMA_SLOPE_MKT_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z",
        "PSY_12_MKT_Z",
        "CR_MA_10_MKT_Z",
        "FIX_ASSETS_DISP_BS_IND_Z",
        "FORCE_EMA_2_MKT_Z",
        "Breadth_industry",
        "SMR_12_MKT_Z",
        "PV_CAPITAL_LOG_MKT_Z",
        "PROV_NOM_RISKS_BS_IND_Z",
        "PVT_REL_20_MKT_Z"
    ],
    "LGBM_low": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ],
    "LGBM_mid": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ],
    "LGBM_high": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ],
    "XGB_low": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ],
    "XGB_mid": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ],
    "XGB_high": [
        "Breadth_global",
        "LOANS_OTH_BANKS_BS_IND_Z",
        "DAYS_SINCE_LAST_DOWN_FRACTAL_MKT_Z",
        "STC_10_23_50_MKT_Z",
        "BORROW_CENTRAL_BANK_BS_IND_Z",
        "LESS_BEG_BAL_CASH_EQU_CF_IND_Z",
        "FORCE_LOG_TANH_MKT_Z",
        "AROON_DOWN_25_MKT_Z",
        "DAYS_SINCE_LAST_UP_FRACTAL_MKT_Z",
        "IFT_RSI_14_MKT_Z",
        "CRSI_STREAK_RSI2_MKT_Z",
        "BOTTOM_BUILD_D_10_MKT_Z",
        "BOTTOM_BUILD_B_5_MKT_Z",
        "SHARPE_10D_MKT_Z",
        "TURNOVER_SHARE_OF_MARKET_MKT_Z",
        "PV_LIMIT_RET_FROM_PRECLOSE_MKT_Z",
        "DAYS_SINCE_UPDATE_BS_MKT_Z",
        "PRODUCTIVE_BIO_ASSETS_BS_IND_Z",
        "DAYS_SINCE_UPDATE_IC_MKT_Z"
    ]

** 模型训练 **
如上所述，不同的模型使用各自的训练/验证集进行训练。

** 调仓规则 **
测试集范围：2026-04-01至2026-10-27的全部数据. 调仓日为每周的特定weekday调仓， 如当天无法交易则后延一天, weekday需要在一开始选定（即视为策略变量）。 比如选定在周一调仓，则只在周一进行调仓； 若周一当天无法交易， 则后延至该周的周二调仓。

*** 持仓标的的打分逻辑 ***
** 机器学习模型 ElasticNet, LightGBM, XGBoost 的打分 **
步骤1， 以当天的截面因子（242个特征，或各模型的消融实验选择的特征）为输入，评估未来5天的总收益率。
步骤2， 以评估得到的未来5天的总收益率为得分

** 动态选择模型 - DynamicSwitch **
模型默认从LGBM_24开始, 每10天依照过去10天平均IC值，切换为表现最好的模型。 若后缀为 "_IR", 则采用IR值而非IC值作为标准.

** 动态加权模型 - DynamicSwitch2 **
模型默认从LGBM_24开始, 每10天, 以过去10天平均IC值为权重, 计算各股的加权预测收益率， 然后以此作为排序依据。 权重的计算方式为取IC值的平方， 然后进行归一化。 若后缀为 "_IR", 则采用IR值而非IC值作为标准.

*** 回测方式 ***
步骤1， 每5天进行调仓：用各模型（含动态选择模型）进行打分， 然后按照分数排名前25进行等权持仓的调仓。
步骤2， 每天计算PNL：按照当天的收益率来计算净值。
步骤3， 每天计算并记录模型IC值（spearman r）。
步骤4， 每10天更新动态选择模型：把动态选择模型设定为过去10天平均IC值最高的模型。


*** 回测结果 ***
** Figure_6_pnl **
该图展示了全部模型（包括所有子模型以及两种DynamicSwitch策略）中，总收益率前10的模型， 从2026-04-01到2026-10-27的收益率曲线。如图所示， DynamicSwitch 以及 DynamicSwitch2 基本在大部分时间里都明显领先于绝大部分的单一子模型。 其中， 采取硬切换（即每次调仓时，只有一个模型被选择）的DynamicSwitch， 无论以模型在10天窗口期内的IC还是IR值为判据， 均在行情上涨阶段（4月到7月）， 获得了接近1.6倍的收益，优于最好单一子模型LGBM-high（收益约为1.5倍）。 由此可见， 动态选择模型 DynamicSwitch 能通过评估各个子模型在10天历史窗口内的表现（通过模型的IC或IR值衡量）选出最佳子模型， 即选取当下行情中最优的子模型而非直接识别行情本身， 在回测的总收益率方面， 显著优于使用完整数据训练的树模型（LGBM/XGB-22/23/24）。 
然而， 该策略依然存在局限。 自7月以来， 行情急转直下， 该策略因为需要固定持有25只股票， 所以总收益率难免会伴随大盘下跌。 而该下跌， 是无法通过历史窗口数据来进行预测的。 从风控的角度出发， 该策略的执行还需要交易员依据场外因素， 比如宏观环境进行判别。 

** Figure_7_sharpe, Figure_8_drawdown **
为与Figure_6对应的 30天滚动夏普比率以及最大回撤。
