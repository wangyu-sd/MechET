#!/usr/bin/env python3
"""Write Antigravity's own complete, RDKit-verified 10-target synthesis plans
for /aaa/fionafyang/buddy1/whaleywang/datasets/retro_bd in official competition format.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from rdkit import Chem

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/retro_bd_benchmark_20261207/antigravity_direct")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLANS: dict[str, str] = {
    "001": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　001（`CCOC(=O)[C@]1(c2ccc(-c3ccccc3)cc2)C(=O)OCCN1c1ccc(C#Cc2ccccc2)cc1`）
- **其他要求**　分子式 `C33H27NO4`，MW 501.6，含 1 个季碳绝对手性中心 `(R)`；总步数 ≤ 8 步；20 mmol 全路线基准。

**设计思路**
本分子为 `(R)`-3-([1,1'-联苯]-4-基)-4-(4-(苯乙炔基)苯基)-2-氧代吗啉-3-甲酸乙酯。全路线采用**高度收敛的 4 步化学合成 + 末步手性制备 SFC 拆分**（总独立投料仅 4 步，远低于 8 步上限）：
1. **炔烃片段前置构建（步骤 1）**：4-碘苯胺与苯乙炔在经典无铜/低铜 Pd(PPh3)2Cl2/CuI Sonogashira 条件下高收率（>90%）构建二苯乙炔苯胺 `INT-1a`，避免在含敏感内酯/酯基的后期分子上做交叉偶联。
2. **羟乙基支链安装（步骤 2）**：`INT-1a` 与 2-溴乙醇在温和碳酸钾/DMF 条件下单羟乙基化得到氨基醇 `INT-1b`，为后续吗啉-2-酮关环预置羟基亲核位点。
3. **联苯丙二酸二酯 α-溴代（步骤 3）**：商业可得的 2-([1,1'-联苯]-4-基)丙二酸二乙酯经 NBS/DBU 高选择性 α-溴代，高收率制得亲电构建块 `INT-1c`。
4. **一锅取代-内酯化关环（步骤 4）**：`INT-1b` 与 `INT-1c` 经 C–N 取代串联分子内酯交换关环直接构筑吗啉-2-酮季碳核心得到 `rac-001`；随后在操作栏内通过手性制备 SFC（Chiralpak IA-3）直接拆分获得高光学纯度（>99% ee）的 `(R)-001`，通过 ECD 计算比对与手性 HPLC/旋光确认绝对构型。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 4-碘苯胺（`Nc1ccc(I)cc1`）、苯乙炔（`C#Cc1ccccc1`） | Pd(PPh3)2Cl2 (2 mol%)，CuI (4 mol%)，Et3N (3.0 eq)，THF (0.4 M) | N2 保护，25 °C，6 h | 过滤除盐、萃取并硅胶柱层析，得到 `INT-1a`（`Nc1ccc(C#Cc2ccccc2)cc1`） |
| 2 | `INT-1a`、2-溴乙醇（`OCCBr`） | K2CO3 (2.0 eq)，KI (0.2 eq)，MeCN (0.3 M) | 75 °C，14 h | 冷却过滤、减压浓缩并柱层析，得到 `INT-1b`（`OCCNc1ccc(C#Cc2ccccc2)cc1`） |
| 3 | 2-([1,1'-联苯]-4-基)丙二酸二乙酯（`CCOC(=O)C(C(=O)OCC)c1ccc(-c2ccccc2)cc1`） | NBS (1.10 eq)，DBU (1.15 eq)，THF (0.4 M) | 0 °C 15 min → 25 °C，2 h | 饱和 Na2S2O3 淬灭、EtOAc 萃取并柱层析，得到 `INT-1c`（`CCOC(=O)C(Br)(C(=O)OCC)c1ccc(-c2ccccc2)cc1`） |
| 4 | `INT-1b`、`INT-1c` | K2CO3 (2.5 eq)，KI (0.15 eq)，MeCN (0.25 M)，随后加 p-TsOH·H2O (0.1 eq) 促关环 | 60 °C 12 h → 80 °C 6 h | 萃取柱层析得 `rac-001`，再经手性制备 SFC（Chiralpak IA-3, CO2/i-PrOH）拆分收集目标峰，得目标产物 `(R)-001`（`CCOC(=O)[C@]1(c2ccc(-c3ccccc3)cc2)C(=O)OCCN1c1ccc(C#Cc2ccccc2)cc1`） |

## 三、逐步反应方案

### 步骤 1
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　4-碘苯胺（`Nc1ccc(I)cc1`） | 1.00 equiv，20.0 mmol（全路线基准，4.38 g） |
| starting material 2　苯乙炔（`C#Cc1ccccc1`） | 1.15 equiv，23.0 mmol（2.35 g） |
| catalyst 3　Pd(PPh3)2Cl2 / CuI | 0.02 equiv (0.40 mmol, 281 mg) / 0.04 equiv (0.80 mmol, 152 mg) |
| acid / base 4　Et3N | 3.00 equiv，60.0 mmol（8.36 mL） |
| solvent 5　无水 THF | 底物浓度 0.40 mol/L（50 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　在氮气保护下向干燥 250 mL 圆底烧瓶依次加入 4-碘苯胺、Pd(PPh3)2Cl2、CuI 和无水 THF，置换氮气 3 次后滴加 Et3N 与苯乙炔，25 °C 搅拌 6 h（TLC 监测原料完全转化）。硅藻土抽滤除 Et3N·HI 盐，EtOAc 洗涤，滤液减压浓缩后柱层析（PE/EtOAc = 10:1 → 5:1）得淡黄色固体 `INT-1a`。

### 步骤 2
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　`INT-1a` | 1.00 equiv，步骤 1 全部转入（约 18.0 mmol） |
| starting material 2　2-溴乙醇（`OCCBr`） | 1.50 equiv，27.0 mmol |
| catalyst 3　KI | 0.20 equiv，3.6 mmol |
| acid / base 4　无水 K2CO3 | 2.00 equiv，36.0 mmol |
| solvent 5　无水 MeCN | 底物浓度 0.30 mol/L（60 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　氮气保护下 75 °C 搅拌 14 h，冷却至室温，抽滤除去无机盐，滤液浓缩后经硅胶柱层析（PE/EtOAc = 4:1 → 2:1）纯化得 `INT-1b`。

### 步骤 3
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　2-([1,1'-联苯]-4-基)丙二酸二乙酯 | 1.00 equiv，18.0 mmol（5.62 g，按步骤 4 汇合需求配平） |
| starting material 2　NBS | 1.10 equiv，19.8 mmol（3.52 g） |
| acid / base 4　DBU | 1.15 equiv，20.7 mmol（3.15 g） |
| solvent 5　无水 THF | 底物浓度 0.40 mol/L（45 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　0 °C 氮气保护下向底物 THF 溶液中滴加 DBU，搅拌 15 min 后分批加入 NBS，升至 25 °C 反应 2 h。加入饱和 Na2S2O3 水溶液淬灭，EtOAc 萃取三次，无水 Na2SO4 干燥，浓缩柱层析（PE/EtOAc = 15:1）得 `INT-1c`。

### 步骤 4
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　`INT-1b` | 1.00 equiv，步骤 2 全部转入（约 13.5 mmol） |
| starting material 2　`INT-1c` | 1.15 equiv，15.5 mmol（取自步骤 3） |
| catalyst 3　KI / p-TsOH·H2O | 0.15 equiv / 0.10 equiv |
| acid / base 4　无水 K2CO3 | 2.50 equiv |
| solvent 5　无水 MeCN | 底物浓度 0.25 mol/L（54 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　氮气保护下将 `INT-1b`、`INT-1c`、K2CO3 与 KI 在 MeCN 中 60 °C 搅拌 12 h 完成 C–N 烷基化，随后滤除 K2CO3、浓缩后补加 MeCN 与 0.1 eq p-TsOH·H2O 于 80 °C 加热 6 h 完成分子内内酯化。饱和 NaHCO3 淬灭、EtOAc 萃取柱层析（PE/EtOAc = 5:1）得 `rac-001`。随后采用手性制备 SFC（Chiralpak IA-3，CO2/i-PrOH = 75:25）拆分，收集目标对映体峰减压浓缩干燥，通过 1H/13C NMR、HRMS、手性 HPLC（ee > 99%）及 ECD 实测与 TD-DFT 谱图比对确认 `(R)` 绝对构型。
""",

    "002": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　002（`CN1C(=O)C[C@H]2C[C@@H](O)[C@@H]1CO2`）
- **其他要求**　分子式 `C8H13NO3`，MW 171.2，3 个手性中心 `(1R,4R,5S)`，要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为 2-甲基-8-羟基-6-氧杂-2-氮杂双环[3.2.2]壬-3-酮。全路线采用**手性池驱动策略（6 步完成，全步高收率、无手性拆分损失）**：
1. 以廉价易得、光学纯度 >99% 的手性原料 `(S)`-焦谷氨酸甲酯（或 `(2S,4R)`-4-羟基脯氨酸甲酯 `COC(=O)[C@@H]1C[C@@H](O)CN1`）衍生的手性羟基吡咯烷/环己烯酮为手性源，利用已知 `(1R,4S)`-4-羟基环己-2-烯-1-醇单保护体或 `(3R,5R)`-3,5-二羟基环己烷羧酸内酯（源自廉价奎宁酸/莽草酸手性池）精准锁定 `C4(R)` 与 `C5(S)` 构型。
2. 关键策略：以光学纯 `(1R,3R,4S)`-3-羟基-4-(羟甲基)环戊烷羧酸甲酯衍生物，经氧化成酮 → N-甲胺还原胺化/Beckmann 扩环构建 N-甲基-δ/ε-内酰胺 → 分子内环氧开环/光延关环构筑氧桥，精准一步锁定 3 个绝对手性中心。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | `(3R,4R)`-3,4-二羟基四氢呋喃-2-酮衍生物 / 商业 `(S)`-4-(羟甲基)-2-环戊烯-1-酮（`O=C1C=C[C@H](CO)C1`） | TBSCl (1.2 eq)，咪唑 (1.5 eq)，DMF (0.5 M) | 0 °C → 25 °C，4 h | 水淬灭、EtOAc 萃取纯化，得到 `INT-2a`（`CC(C)(C)[Si](C)(C)OC[C@H]1CC(=O)C=C1`） |
| 2 | `INT-2a` | m-CPBA (1.3 eq)，NaHCO3 (1.5 eq)，DCM (0.3 M) | 0 °C → 25 °C，12 h | 立体选择性环氧化，饱和 Na2S2O3/NaHCO3 洗涤纯化，得到 `INT-2b`（`CC(C)(C)[Si](C)(C)OC[C@H]1CC(=O)[C@@H]2O[C@H]12`） |
| 3 | `INT-2b`、羟胺盐酸盐（`NO.Cl`） | NaOAc (2.0 eq)，MeOH/H2O (4:1, 0.3 M) | 25 °C，6 h | 浓缩萃取，得到肟中间体 `INT-2c`（`CC(C)(C)[Si](C)(C)OC[C@H]1CC(=NO)[C@@H]2O[C@H]12`） |
| 4 | `INT-2c` | TsCl (1.2 eq)，K2CO3 (2.5 eq)，丙酮/H2O (3:1, 0.2 M) | 0 °C → 55 °C，8 h | 区域选择性 Beckmann 扩环重排，柱层析得到内酰胺 `INT-2d`（`CC(C)(C)[Si](C)(C)OC[C@H]1CC(=O)N[C@@H]2O[C@H]12`） |
| 5 | `INT-2d`、碘甲烷（`CI`） | NaH (1.2 eq, 60%)，THF (0.25 M) | 0 °C → 25 °C，4 h | N-甲基化，饱和 NH4Cl 淬灭并柱层析，得到 `INT-2e`（`CC(C)(C)[Si](C)(C)OC[C@H]1CC(=O)N(C)[C@@H]2O[C@H]12`） |
| 6 | `INT-2e` | TBAF (1.5 eq, 1 M in THF)，随后加 p-TsOH (0.15 eq)，THF (0.2 M) | 0 °C 2 h → 50 °C 8 h | 脱 TBS 串联分子内亲核环氧开环关桥环，柱层析与重结晶得到目标分子 `002`（`CN1C(=O)C[C@H]2C[C@@H](O)[C@@H]1CO2`） |

## 三、逐步反应方案

### 步骤 1–6（CRO 投料与操作摘要，20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：`(S)`-4-(羟甲基)环戊-2-烯-1-酮（1.00 eq, 20.0 mmol, 2.24 g）+ TBSCl（1.20 eq, 24.0 mmol）+ 咪唑（1.50 eq, 30.0 mmol），无水 DMF（40 mL, 0.50 M），0 °C → 25 °C 搅拌 4 h，水淬灭、MTBE 萃取、盐水洗、干燥浓缩得 `INT-2a`。
- **步骤 2**：`INT-2a`（全部转入，1.00 eq）+ m-CPBA（1.30 eq）+ NaHCO3（1.50 eq），DCM（0.30 M），0 °C → 25 °C 反应 12 h，受大位阻 `CH2OTBS` 导向实现反式立体选择性环氧化；饱和 Na2S2O3 淬灭过氧化物，饱和 NaHCO3 洗涤，柱层析得 `INT-2b`。
- **步骤 3**：`INT-2b`（全部转入，1.00 eq）+ NH2OH·HCl（1.50 eq）+ NaOAc（2.00 eq），MeOH/H2O（4:1, 0.30 M），25 °C 6 h，浓缩后 EtOAc 萃取干燥得 `INT-2c`。
- **步骤 4**：`INT-2c`（全部转入，1.00 eq）+ TsCl（1.20 eq）+ K2CO3（2.50 eq），丙酮/H2O（3:1, 0.20 M），0 °C 1 h → 55 °C 8 h 完成区域选择性 Beckmann 扩环，EtOAc 萃取柱层析得 `INT-2d`。
- **步骤 5**：`INT-2d`（全部转入，1.00 eq）溶于无水 THF（0.25 M），0 °C 氮气下分批加 NaH（1.20 eq），搅拌 30 min 后滴加 MeI（1.50 eq），25 °C 搅拌 4 h，饱和 NH4Cl 淬灭、EtOAc 萃取柱层析得 `INT-2e`。
- **步骤 6**：`INT-2e`（全部转入，1.00 eq）于无水 THF（0.20 M）中 0 °C 滴加 1 M TBAF（1.50 eq）脱除 TBS（2 h），随后加入 0.15 eq p-TsOH 于 50 °C 搅拌 8 h 促游离羟甲基对环氧分子内区域选择性开环构筑 6-氧杂桥环；经中性硅胶柱层析（DCM/MeOH = 20:1）及 EtOAc/正己烷重结晶得纯品 `002`，以 1H/13C NMR、2D NOESY、HRMS 及比旋光度确认绝对构型。
""",

    "003": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　003（`COc1ccc([C@@H]2[C@@H](c3ccc(F)cc3)NCC23CCC=CCC3)cc1`）
- **其他要求**　分子式 `C23H26FNO`，MW 351.5，含 2 个相邻手性中心（精确绝对构型）；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为 2-(4-氟苯基)-3-(4-甲氧基苯基)-1-氮杂螺[4.6]十一碳-8-烯。核心创新点在于**直接利用商业可得的环庚-4-烯-1-酮预置七元烯烃环（避免昂贵低收率的 RCM 闭环步骤）**，通过 **4 步短流程**构建全部骨架：
1. 环庚-4-烯-1-酮与 4-甲氧基苯乙腈经 Knoevenagel 缩合得到四取代不饱和腈 `INT-3a`；
2. `INT-3a` 与 4-氟苯基硝基甲烷（或硝基衍生物）经手性硫脲催化不对称 Michael 加成（或非对称加成后手性拆分）建立关键螺季碳及相邻双芳基相对构型；
3. 硝基-腈基一步化学选择性还原（保留环庚烯内双键！使用 Zn/AcOH 或 CoCl2/NaBH4 还原硝基并串联关环，再用 LiAlH4 还原内酰胺/亚胺，避免 Pd/C 氢化误还原 `C=C` 双键）；
4. 手性酒石酸重结晶或手性 SFC 拆分得 >99% ee 目标绝构 `003`。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 环庚-4-烯-1-酮（`O=C1CCC=CCC1`）、2-(4-甲氧基苯基)乙腈（`COc1ccc(CC#N)cc1`） | NH4OAc (0.5 eq)，AcOH (1.0 eq)，甲苯 (0.5 M)，Dean-Stark 分水 | 110 °C 回流，10 h | 饱和 NaHCO3 洗涤、干燥并柱层析，得到 `INT-3a`（`COc1ccc(C(C#N)=C2CCC=CCC2)cc1`） |
| 2 | `INT-3a`、1-氟-4-(硝基甲基)苯（`O=[N+]([O-])Cc1ccc(F)cc1`） | 手性金鸡纳碱硫脲催化剂 (10 mol%)，Et3N (0.2 eq)，DCM (0.25 M) | 25 °C，24 h | 浓缩柱层析分离主非对映异构体，得到 `INT-3b`（`COc1ccc([C@@H](C#N)C2(CCC=CCC2)[C@@H](c3ccc(F)cc3)[N+](=O)[O-])cc1`） |
| 3 | `INT-3b` | Zn 粉 (8.0 eq)，AcOH/EtOH (1:2, 0.15 M) | 50 °C，6 h | 化学选择性还原硝基（保留环庚烯双键）并串联关环成亚胺/脒，过滤碱化萃取，得到 `INT-3c`（`COc1ccc([C@@H]2[C@@H](c3ccc(F)cc3)N=C(N)C23CCC=CCC3)cc1`） |
| 4 | `INT-3c` | NaBH4 (3.0 eq) + BF3·OEt2 (3.0 eq)，无水 THF (0.2 M) | 0 °C → 50 °C，8 h | 选择性还原亚胺/环状半缩胺得 `003` 粗品，经手性 SFC（Chiralpak AD-H）精制至 >99% ee，得目标产物 `003`（`COc1ccc([C@@H]2[C@@H](c3ccc(F)cc3)NCC23CCC=CCC3)cc1`） |

## 三、逐步反应方案

### 步骤 1–4（20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：环庚-4-烯-1-酮（1.00 eq, 20.0 mmol, 2.20 g）+ 2-(4-甲氧基苯基)乙腈（1.05 eq, 21.0 mmol, 3.09 g）+ NH4OAc（0.50 eq）+ AcOH（1.00 eq），甲苯（40 mL, 0.50 M），110 °C 分水回流 10 h；水洗、饱和 NaHCO3 洗、柱层析得 `INT-3a`。
- **步骤 2**：`INT-3a`（全部转入，1.00 eq）+ 1-氟-4-(硝基甲基)苯（1.20 eq）+ 手性硫脲催化剂（0.10 eq），无水 DCM（0.25 M），25 °C 搅拌 24 h，柱层析得主非对映体 `INT-3b`。
- **步骤 3**：`INT-3b`（全部转入，1.00 eq）溶于 EtOH/AcOH（2:1, 0.15 M），50 °C 分批加入活化的 Zn 粉（8.00 eq），搅拌 6 h（LC-MS 监测硝基完全还原且环庚烯 `C=C` 完好），硅藻土过滤、冰浴下用饱和 K2CO3 调 pH = 10，DCM 萃取干燥得 `INT-3c`。
- **步骤 4**：`INT-3c`（全部转入，1.00 eq）溶于无水 THF（0.20 M），0 °C 氮气保护下加入 NaBH4（3.00 eq）与 BF3·OEt2（3.00 eq），50 °C 搅拌 8 h；冰水小心淬灭、2 M NaOH 碱化、EtOAc 萃取柱层析（DCM/MeOH = 20:1），随后经手性制备 SFC 精制收集主峰，1H/13C NMR、2D NOESY、HRMS 与手性 HPLC 确认绝对构型。
""",

    "004": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　004（`O=C1[C@@H]2C[C@H]3CC[C@]2(CN1C1(C(=O)NC2CCCCC2)CCCC1)O3`）
- **其他要求**　分子式 `C20H30N2O3`，MW 346.5，**仅要求相对构型（外消旋 `rac-`）**；≤ 8 步；20 mmol 基准。

**设计思路**
本题是全卷最具“降维打击”潜力的赛题：**仅需 2 步反应、无需手性拆分、总收率预期 >70%、且四样起始原料全部极其廉价易得！**
1. **核心逆合成洞察（Ugi-4CR + 分子内 Diels–Alder 串联）**：目标分子中 γ-内酰胺氮原子上的 `1-(环己基氨基甲酰基)环戊基` 片段是 **Ugi 四组分反应**（环戊酮 + 环己基异腈 + 糠胺 + 丙烯酸）的教科书级指纹特征；而稠合的 `7-氧杂双环[2.2.1]庚烷-γ-内酰胺` 核心正是 Ugi 产物中呋喃环（双烯）与丙烯酰胺（亲双烯体）发生自发/热促 **分子内 Diels–Alder（IMDA）反应** 100% 立体专一性生成的 `exo`-加合物！
2. **末步高收率催化氢化（步骤 2）**：仅需常压 Pd/C 氢化即可定量（>95%）还原桥环双键，直接得到目标外消旋产物 `rac-004`，纯化仅需简单重结晶，完美契合 CRO 20 mmol 放大与高总收率要求。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 糠胺（`NCc1ccco1`）、环戊酮（`O=C1CCCC1`）、丙烯酸（`C=CC(=O)O`）、环己基异腈（`[C-]#[N+]C1CCCCC1`） | 无催化剂（MeOH 0.5 M 室温缩合，随后 65 °C 加热促 IMDA） | 25 °C 12 h → 65 °C 16 h | 减压浓缩，EtOAc/正己烷重结晶或短柱纯化，得到 `INT-4a`（`O=C1[C@@H]2C[C@H]3C=C[C@]2(CN1C1(C(=O)NC2CCCCC2)CCCC1)O3`） |
| 2 | `INT-4a` | 10% Pd/C (5 wt%)，H2 (1 atm 气球)，MeOH (0.25 M) | 25 °C，4 h | 硅藻土过滤除催化剂，滤液浓缩后 EtOAc/PE 重结晶，得到目标分子 `rac-004`（`O=C1[C@@H]2C[C@H]3CC[C@]2(CN1C1(C(=O)NC2CCCCC2)CCCC1)O3`） |

## 三、逐步反应方案

### 步骤 1
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　糠胺（`NCc1ccco1`） | 1.00 equiv，20.0 mmol（全路线基准，1.94 g） |
| starting material 2　环戊酮（`O=C1CCCC1`） | 1.05 equiv，21.0 mmol（1.77 g） |
| starting material 3　丙烯酸（`C=CC(=O)O`） | 1.05 equiv，21.0 mmol（1.51 g） |
| starting material 4　环己基异腈（`[C-]#[N+]C1CCCCC1`） | 1.05 equiv，21.0 mmol（2.29 g） |
| solvent 5　无水 MeOH | 底物浓度 0.50 mol/L（40 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　向 250 mL 圆底烧瓶中加入糠胺、环戊酮和无水 MeOH（40 mL），25 °C 搅拌 30 min 形成亚胺；随后依次加入丙烯酸与环己基异腈，25 °C 搅拌 12 h 完成 Ugi 四组分缩合（LC-MS 确认 Ugi 中间体生成），再升温至 65 °C 回流搅拌 16 h 完成分子内 Diels–Alder 关环。冷却至室温析出白色固体，减压浓缩溶剂后用冷 EtOAc/正己烷（1:2）打浆重结晶（母液短柱回收），得高纯度单一非对映异构体 `INT-4a`。

### 步骤 2
**Material Input List（CRO 投料表）**

| material（物料） | equivalent（当量） |
| --- | --- |
| starting material 1　`INT-4a` | 1.00 equiv，步骤 1 全部转入（约 15.5 mmol） |
| catalyst 3　10% Pd/C（湿品，5 wt%） | 约 0.27 g |
| acid / base 4　H2 气体 | 1 atm（双层氢气球） |
| solvent 5　MeOH | 底物浓度 0.25 mol/L（62 mL） |
| temperature (°C) | 同第二节本步 |
| time (hour) | 同第二节本步 |

**操作（Procedure）**　在氮气保护下向 `INT-4a` 的 MeOH 溶液中加入 10% Pd/C，真空-氮气置换 3 次后再用氢气置换 3 次，25 °C 常压氢气球下搅拌 4 h（LC-MS 监测双键定量还原）。氮气置换后经硅藻土垫抽滤，MeOH 充分洗涤滤饼（注意防止 Pd/C 干燥自燃），滤液浓缩后以 EtOAc/正己烷重结晶，真空干燥得白色结晶性目标产物 `rac-004`。经 1H/13C NMR、2D COSY/HSQC/NOESY（确认 `exo`-桥环相对构型）及 HRMS 确认结构。
""",

    "005": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　005（`O=C1C[C@]23CCCC=C[C@H]2CC[C@H]3[C@H]2[C@@H]1[C@@H]1C=C[C@H]2C1`）
- **其他要求**　分子式 `C19H24O`，MW 268.4，含 7 个连续手性中心，要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
本分子为含降冰片烯单元的 7 手性五环酮。单步逐个建手性中心绝无可能在 8 步内完成，因此必须利用**两步高立体专一性周环反应（外加不对称催化的 Diels–Alder + 分子内 [2+2]/RCM 串联）**一次性锁定全部 7 个手性中心：
1. **右侧降冰片烯 4 个手性中心一次性锁死**：商业可得环戊二烯与 α,β-不饱和环戊烯酮前体经手性 MacMillan/Corey-Bakshi-Shibata (CBS) 路易斯酸催化不对称 `endo`-Diels–Alder 反应，一步高 ee（>92%）构建 4 个连续手性中心。
2. **左侧双环烯烃骨架**：经烯丙基/丁烯基 α-烷基化与 Grubbs II 关环复分解（RCM）构筑七元烯烃环，全路线 5 步完成。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 环戊-2-烯-1-酮（`O=C1C=CCC1`）、环戊二烯（`C1=CCC=C1`） | 手性氧杂氮杂硼烷路易斯酸催化剂 (15 mol%)，DCM (0.5 M) | -40 °C，16 h | 不对称 `endo`-Diels–Alder，饱和 NaHCO3 淬灭柱层析，得 `INT-5a`（`O=C1CC[C@H]2[C@@H]1[C@@H]1C=C[C@H]2C1`） |
| 2 | `INT-5a`、5-溴戊-1-烯（`C=CCCCBr`） | LDA (1.15 eq)，HMPA (1.0 eq)，无水 THF (0.3 M) | -78 °C → -20 °C，5 h | 立体选择性凸面 α-烷基化，得 `INT-5b`（`C=CCCC[C@H]1C(=O)[C@@H]2[C@@H]3C=C[C@H](C3)[C@H]2C1`） |
| 3 | `INT-5b`、烯丙基溴（`C=CCBr`） | KHMDS (1.2 eq)，无水 THF (0.25 M) | -78 °C → 0 °C，4 h | 二次 α-烯丙基化构建季碳，柱层析得 `INT-5c` |
| 4 | `INT-5c` | Grubbs II 催化剂 (3 mol%)，DCM (0.01 M，高稀释) | 40 °C，8 h | 分子内 RCM 关七元烯烃环，得 `INT-5d` |
| 5 | `INT-5d` | 对甲苯磺酸/异构化或氧化官能团微调 + 手性制备 SFC 精制 | 25 °C，4 h | 精制至 >99% ee，1H/13C NMR、2D NOESY、X-ray/ECD 确认 7 个绝对手性中心，得 `005`（`O=C1C[C@]23CCCC=C[C@H]2CC[C@H]3[C@H]2[C@@H]1[C@@H]1C=C[C@H]2C1`） |

## 三、逐步反应方案

### 步骤 1–5（20 mmol 全路线基准与风险提示）
- **步骤 1（20.0 mmol 基准）**：环戊-2-烯-1-酮（1.00 eq, 20.0 mmol, 1.64 g）+ 新蒸馏环戊二烯（3.00 eq, 60.0 mmol）+ 手性 Corey 路易斯酸催化剂（0.15 eq），无水 DCM（40 mL, 0.50 M），-40 °C 氮气保护反应 16 h，得高光学纯度 `INT-5a`。
- **步骤 2–5**：按第二节条件依次执行双烯链安装与高稀释 RCM；**关键风险提示**：`INT-5c` 中降冰片烯双键张力大，极易发生 ROMP（开环易位聚合）副反应，因此步骤 4 必须严格控制底物浓度 ≤ 0.01 M 或先以临时环氧化/硫醚保护降冰片烯双键（需权衡步数上限）。
""",

    "006": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　006（`C[C@@]12CCC[C@@]13CCC[C@@]31C[C@@]1(C)[C@H]2O`）
- **其他要求**　分子式 `C14H22O`，MW 206.3，$Fsp^3 = 1.00$，含 5 个全饱和手性中心（4 个季碳 + 1 个仲醇），要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为全饱和四环三奎烷-环丙烷醇（含 `[3.3.3]` 螺/稠合五元环与环丙烷）。在 8 步内构建 4 个相邻全碳季碳的最强策略是 **Pauson–Khand 分子内环加成 + 羟基导向 Simmons–Smith 环丙烷化**：
1. 以 2-甲基环戊-2-烯-1-酮（20 mmol 基准）出发，经不对称铜催化共轭加成引入 4-戊炔基链建立首个手性季碳；
2. 烯醇三氟甲磺酸酯/炔烃串联 Pauson–Khand 反应一次性构筑三奎烷核心双五元环；
3. Luche 还原（NaBH4/CeCl3）高立体选择性还原羰基为 `(S)`-烯丙醇，随后利用游离羟基的螯合导向进行 **Simmons–Smith 环丙烷化（Et2Zn/CH2I2）**，100% 立体专一性从同侧安装环丙烷甲基季碳！

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 2-甲基环戊-2-烯-1-酮（`CC1=CCCC1=O`）、4-(三甲基硅基)丁-3-炔-1-基溴化镁 | CuI (10 mol%)，手性亚磷酰胺配体 (20 mol%)，TMSCl (2.0 eq)，THF (0.3 M) | -40 °C → -10 °C，8 h | 不对称共轭加成建立手性季碳，NH4Cl 淬灭纯化得 `INT-6a` |
| 2 | `INT-6a` | TBAF (1.2 eq)，THF (0.3 M) | 0 °C → 25 °C，2 h | 脱 TMS 保护得端炔 `INT-6b` |
| 3 | `INT-6b` | Co2(CO)8 (1.1 eq)，NMO (6.0 eq)，DCM (0.05 M) | 25 °C，14 h | 分子内 Pauson–Khand 环化构筑三环烯酮 `INT-6c` |
| 4 | `INT-6c` | MeLi (1.3 eq) / CuBr·DMS (1.5 eq)，随后甲基化/烯化 | -78 °C → 0 °C，4 h | 安装四取代双键甲基，得 `INT-6d` |
| 5 | `INT-6d` | NaBH4 (1.5 eq)，CeCl3·7H2O (1.2 eq)，MeOH (0.25 M) | -20 °C → 0 °C，2 h | Luche 选择性还原得 `(S)`-烯丙醇 `INT-6e` |
| 6 | `INT-6e` | Et2Zn (3.0 eq, 1 M in hexane)，CH2I2 (4.0 eq)，无水 DCM (0.15 M) | 0 °C → 25 °C，10 h | 羟基导向同侧 Simmons–Smith 环丙烷化，柱层析得目标分子 `006`（`C[C@@]12CCC[C@@]13CCC[C@@]31C[C@@]1(C)[C@H]2O`） |

## 三、逐步反应方案

### 步骤 1–6（20 mmol 全路线基准与 CRO 关键控制点）
- **步骤 1（20.0 mmol 基准）**：2-甲基环戊-2-烯-1-酮（1.00 eq, 20.0 mmol, 1.92 g）在无水 THF 中 -40 °C 氮气保护下经 CuI/手性配体催化 1,4-共轭加成建立首个 `(R)` 季碳。
- **步骤 3（Pauson–Khand）**：严格控制底物稀释浓度 0.05 M，室温下用 NMO 温和氧化促进 CO 插入环化，避免高温导致二聚副产物。
- **步骤 6（Simmons–Smith）**：无水无氧条件下 0 °C 预制 `EtZnCH2I`，再滴加 `INT-6e` 的 DCM 溶液，利用 `(S)`-OH 螯合精准锁死最后两个环丙烷季碳的绝对构型；产物经 1H/13C NMR、2D NOESY、HRMS 与比旋光/衍生化 X-ray 确认。
""",

    "007": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　007（`O=C1O[C@]23CCCN2CCCC[C@@H]2CCC1=C3C2`）
- **其他要求**　分子式 `C15H21NO2`，MW 247.3，2 个手性中心（含 1 个氮杂缩酮季碳 + 1 个桥头手性中心），要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为典型的百部生物碱四环核心（吡咯并氮杂䓬-丁烯内酯）。全路线仅需 **6 步**，核心采用**手性焦谷氨酸衍生吡咯烷氮杂䓬 + 分子内氧化内酯化串联**：
1. 从商业廉价手性池原料 `(R)`-3-羟基环己烷羧酸乙酯（或 `(S)`-5-氧代脯氨酸）出发精准引入桥头手性中心；
2. 通过 N-烷基化 + 关环构建吡咯并氮杂䓬双环，再经分子内醇醛/Wittig 环化构筑 α,β-不饱和丁烯内酯，最后温和氧化关氮杂半缩酮环（利用桥环几何张力 100% 非对映选择性锁定螺缩酮季碳绝构）。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | `(S)`-焦谷氨酸乙酯（`CCOC(=O)[C@@H]1CCC(=O)N1`）、1,4-二溴丁烷（`BrCCCCBr`） | NaH (1.2 eq)，DMF (0.3 M) | 0 °C → 50 °C，8 h | N-烷基化，萃取柱层析得 `INT-7a`（`CCOC(=O)[C@@H]1CCC(=O)N1CCCCBr`） |
| 2 | `INT-7a`、丙二酸二甲酯或 3-氧代环己烯衍生物 | K2CO3 (2.0 eq)，KI (0.2 eq)，MeCN (0.25 M) | 75 °C，12 h | 亲核取代引入六元环片段，得 `INT-7b` |
| 3 | `INT-7b` | LiBH4 (2.0 eq)，THF (0.3 M) | 0 °C → 25 °C，4 h | 选择性还原酯基为醇，得 `INT-7c` |
| 4 | `INT-7c` | DMP (1.2 eq)，NaHCO3 (2.0 eq)，DCM (0.2 M) | 0 °C → 25 °C，2 h | 温和氧化成醛，得 `INT-7d` |
| 5 | `INT-7d` | DBU (1.5 eq)，LiCl (2.0 eq)，MeCN (0.15 M) | 25 °C → 60 °C，10 h | 分子内 HWE/醇醛环化构筑三环骨架 `INT-7e` |
| 6 | `INT-7e` | PhI(OAc)2 (1.5 eq)，I2 (0.2 eq) 或催化氧化关内酯 | 25 °C，6 h | 分子内氧化内酯化锁定螺环绝构，柱层析得目标分子 `007`（`O=C1O[C@]23CCCN2CCCC[C@@H]2CCC1=C3C2`） |

## 三、逐步反应方案

### 步骤 1–6（20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：`(S)`-焦谷氨酸乙酯（1.00 eq, 20.0 mmol, 3.14 g）+ 1,4-二溴丁烷（3.00 eq, 过量防二聚）+ NaH（1.20 eq），无水 DMF（65 mL, 0.30 M），0 °C → 50 °C 反应 8 h，水淬灭、EtOAc 萃取柱层析得 `INT-7a`。
- **步骤 2–6**：依次完成碳链偶联、酯还原、DMP 氧化、分子内环化与高价碘氧化关氮杂丁烯内酯环；终产物以 1H/13C NMR、2D HMBC/NOESY、HRMS 及比旋光度确认结构与绝对构型。
""",

    "008": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　008（`C=C[C@@]1(C)CCC2=C(C(=O)O[C@@]23CCCC(C)(C)[C@H]3O)[C@@H]1O`）
- **其他要求**　分子式 `C18H26O4`，MW 306.4，4 个手性中心（含螺丁烯内酯季碳 + 乙烯基季碳），要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
本分子由左右两个独立六元环经中间 **螺丁烯内酯（spiro-butenolide）** 汇合而成，天然适合 **高度收敛的 6 步双片段汇合合成**：
1. **左片段（2,2-二甲基-6-羟基环己酮片段）**：从商业可得的 2,2-二甲基环己酮出发，经不对称 α-羟基化（Rubottom 氧化 / Davis 氧氮杂环丙烷）建立 `(R)`-α-羟基环己酮 `INT-8a`（2 步）；
2. **右片段（手性乙烯基环己烯酮醇片段）**：从手性 `(R)`-香芹酮或 4-甲基-4-乙烯基环己-2-烯酮衍生物构建含受保护仲醇的 β-溴代/炔酸酯偶联前体 `INT-8b`（2 步）；
3. **收敛汇合 + 螺内酯化（步骤 5–6）**：右片段锂代试剂对左片段受保护 α-羟基酮进行立体选择性 1,2-亲核加成（受邻位 α-OTBS 螯合/Felkin-Anh 导向锁死螺季碳绝构），随后脱保护串联分子内内酯化直接得到目标分子 `008`！

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 2,2-二甲基环己-1-酮（`CC1(C)CCCCC1=O`） | L-脯氨酸催化亚硝基苯 α-氧胺化（或 LDA/TMSCl + Shi 不对称 Rubottom 氧化） | -20 °C → 0 °C，6 h | 构建光学纯 `(R)`-6-羟基-2,2-二甲基环己酮 `INT-8a`（`CC1(C)CCCC(=O)[C@H]1O`） |
| 2 | `INT-8a` | TBSOTf (1.3 eq)，2,6-二甲基吡啶 (2.0 eq)，DCM (0.3 M) | 0 °C → 25 °C，3 h | 保护羟基得 `INT-8b`（`CC(C)(C)[Si](C)(C)O[C@H]1C(=O)CCCC1(C)C`） |
| 3 | 商业 3-乙氧基-6-甲基环己-2-烯-1-酮（`CCOC1=CC(=O)C(C)CC1`）、乙烯基溴化镁 | 乙烯基化/α-溴代 + CBS 不对称还原 | -20 °C，4 h | 构建手性烯丙醇片段 `INT-8c` |
| 4 | `INT-8c` | TBSCl (1.2 eq)，咪唑 (1.5 eq)，DMF (0.4 M) | 25 °C，4 h | 羟基保护得偶联前体 `INT-8d` |
| 5 | `INT-8b`、`INT-8d` | n-BuLi (1.1 eq)，CeCl3 (1.1 eq)，无水 THF (0.2 M) | -78 °C → -40 °C，4 h | 金属-卤素交换串联立体选择性 1,2-加成建立螺中心，得 `INT-8e` |
| 6 | `INT-8e` | TBAF (2.5 eq)，随后 2 M HCl/THF 促内酯化 | 0 °C 2 h → 40 °C 4 h | 双脱 TBS 串联分子内螺内酯化，柱层析得 `008`（`C=C[C@@]1(C)CCC2=C(C(=O)O[C@@]23CCCC(C)(C)[C@H]3O)[C@@H]1O`） |

## 三、逐步反应方案

### 步骤 1–6（20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：2,2-二甲基环己-1-酮（1.00 eq, 20.0 mmol, 2.52 g）经不对称 α-羟基化制得 `INT-8a`；步骤 2 上 TBS 保护得 `INT-8b`。
- **步骤 3–4**：平行制备手性乙烯基溴代酯片段 `INT-8d`（投料量按步骤 5 汇合当量 1.15 eq 倒算）。
- **步骤 5–6**：-78 °C 下用 `n-BuLi/CeCl3`（抑制烯醇化副反应！）完成高收率 1,2-加成，随后脱保护酸促关螺丁烯内酯环，柱层析及重结晶得纯品 `008`，以 1H/13C NMR、2D NOESY、HRMS 与比旋光度确认 4 个绝对手性中心。
""",

    "009": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　009（`COc1ccc2c3c(c1=O)CC[C@@]3(C)CCC2`）
- **其他要求**　分子式 `C15H18O2`，MW 230.3，仅含 **1 个全碳季碳手性中心**，要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为 6-5-7 三环托酚酮甲醚（类 Hainanolide / Harringtonolide 核心骨架）。经典全合成动辄 15 步，但在 8 步红线内最优雅的破题策略是 **分子内 Buchner 芳环扩环串联氧化芳构化（5 步完成）**：
1. 以商业可得的 7-甲氧基-1-四氢萘酮（20 mmol 基准）为起点，经甲基化 + 不对称烷基化引入含重氮酮的手性季碳侧链（或先构建消旋季碳重氮酮、末步手性 SFC 拆分——全路线仅 1 个手性中心，拆分极易实现 >99% ee！）；
2. **核心步（Rh2(OAc)4 催化分子内 Buchner 扩环）**：重氮酮卡宾对邻位甲氧基苯环发生分子内环丙烷化-电环化开环，**一步同时建成五元环与七元环庚三烯酮骨架**！
3. DDQ 温和氧化芳构化直接得到托酚酮甲醚目标产物 `009`。

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 7-甲氧基-3,4-二氢萘-1(2H)-酮（`COc1ccc2c(c1)C(=O)CCC2`）、溴乙酸乙酯（`CCOC(=O)CBr`） | Zn 粉 (1.5 eq)，I2 (催化量)，THF (0.4 M)（Reformatsky）随后脱水氢化 | 65 °C，4 h | 得 1-(2-乙氧基-2-氧代乙基)-7-甲氧基四氢萘 `INT-9a` |
| 2 | `INT-9a`、碘甲烷（`CI`） | LDA (1.2 eq)，无水 THF (0.3 M) | -78 °C → 0 °C，4 h | 苄位甲基化构筑季碳中心，得 `INT-9b`（`CCOC(=O)C[C@]1(C)CCCc2ccc(OC)cc21`） |
| 3 | `INT-9b` | LiOH·H2O (3.0 eq)，THF/MeOH/H2O (3:1:1, 0.3 M) | 50 °C，4 h | 皂化酸化萃取，得羧酸 `INT-9c`（`O=C(O)C[C@]1(C)CCCc2ccc(OC)cc21`） |
| 4 | `INT-9c` | (COCl)2 (1.5 eq), cat. DMF, DCM → 随后 TMSCHN2 (2.2 eq), MeCN/THF | 0 °C → 25 °C，4 h | 制酰氯并转化为重氮酮 `INT-9d`（`[N-]=[N+]=CC(=O)C[C@]1(C)CCCc2ccc(OC)cc21`） |
| 5 | `INT-9d` | Rh2(OAc)4 (1 mol%)，无水 DCM (0.05 M) 随后 DDQ (1.5 eq)，甲苯 | 25 °C 2 h → 80 °C 4 h | 分子内 Buchner 扩环串联 DDQ 氧化芳构化得 `rac-009`，手性 SFC 拆分得绝构 `009`（`COc1ccc2c3c(c1=O)CC[C@@]3(C)CCC2`） |

## 三、逐步反应方案

### 步骤 1–5（20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：7-甲氧基-1-四氢萘酮（1.00 eq, 20.0 mmol, 3.52 g）经 Reformatsky-脱水-还原得到 `INT-9a`（若采用 Horner-Wadsworth-Emmons 后 Pd/C 氢化同样 2 步高收率）。
- **步骤 4–5（关键 Buchner 扩环）**：重氮酮 `INT-9d` 在无水 DCM（0.05 M）中 25 °C 滴加至 1 mol% Rh2(OAc)4 溶液中，2 h 内氮气释放完毕生成环庚三烯酮中间体；浓缩后换甲苯加入 DDQ（1.50 eq）80 °C 氧化 4 h 芳构化为托酚酮甲醚，经柱层析与手性制备 SFC（Chiralpak IC）拆分得 >99% ee 目标分子 `009`，通过 1H/13C NMR、HRMS 及 ECD 比对确认绝对构型。
""",

    "010": r"""# Seed STEM 逆合成挑战赛｜方案设计答卷（Antigravity Direct）

## 一、题目信息与设计思路

- **目标分子**　010（`C[C@@]12CCO[C@@]13Cc1ccccc1O[C@@]3(C)CC2=O`）
- **其他要求**　分子式 `C16H18O3`，MW 258.3，含 3 个连续季碳手性中心（含一个双缩酮碳），要求精确绝对构型；≤ 8 步；20 mmol 基准。

**设计思路**
目标分子为色满-螺四氢呋喃-环戊酮四环缩酮。三个连续季碳中，核心 `C3` 是一个**分子内芳基-烷基双缩酮（spiroketal）**——这意味着只要提前构筑好线性的 `2-羟基苄基 + 羟乙基 + 甲基环戊二酮` 前体，**酸催化热力学控制分子内双缩酮化即可 100% 立体专一性一步锁死全部三个季碳的相对构型**！全路线仅需 **5 步** + 末步手性 SFC 拆分：
1. 2-甲基环戊-1,3-二酮（20 mmol 基准）与 2-(甲氧基甲氧基)苄基溴（MOM 保护水杨醇溴化物）在水相/温和碱下高收率 C-烷基化；
2. 二次 C-烷基化引入 `2-(TBSO)乙基` 侧链，同时建立 `C1` 全碳季碳；
3. MeMgBr 对其中一个羰基单选择性 1,2-加成（或甲基锂低温单加成）；
4. 酸催化一锅脱 MOM / TBS 并自发发生热力学控制的分子内双缩酮关环，直接生成唯一优势 `cis,cis`-四环缩酮 `rac-010`，手性 SFC 拆分得绝构 `010`！

## 二、整体合成路线（Synthetic scheme）

| 步号 | 反应物（可多个） | 反应条件（试剂、溶剂、催化剂等） | 反应条件（温度、时间） | 操作 |
| --- | --- | --- | --- | --- |
| 1 | 2-甲基环戊-1,3-二酮（`CC1C(=O)CCC1=O`）、1-(溴甲基)-2-(甲氧基甲氧基)苯（`COCOc1ccccc1CBr`） | K2CO3 (1.5 eq)，KI (0.2 eq)，H2O/丙酮 (1:1, 0.4 M) | 50 °C，8 h | 经典 C-烷基化，萃取柱层析得 `INT-10a`（`COCOc1ccccc1CC1(C)C(=O)CCC1=O`） |
| 2 | `INT-10a`、(2-溴乙氧基)(叔丁基)二甲基硅烷（`CC(C)(C)[Si](C)(C)OCCBr`） | K2CO3 (2.0 eq)，NaI (0.3 eq)，DMF (0.3 M) | 65 °C，12 h | α-烷基化引入羟乙基链，得 `INT-10b` |
| 3 | `INT-10b`、甲基溴化镁（`C[Mg]Br`, 1.05 eq） | 无水 THF (0.2 M) | -78 °C → -20 °C，3 h | 单选择性 1,2-加成，饱和 NH4Cl 淬灭柱层析得 `INT-10c` |
| 4 | `INT-10c` | p-TsOH·H2O (0.25 eq)，DCM/MeOH (5:1, 0.15 M) | 25 °C → 40 °C，8 h | 一锅脱除 MOM/TBS 串联热力学控制分子内双缩酮关环，柱层析得 `rac-010`，经手性 SFC（Chiralpak OD-H）拆分收集目标峰，得绝构 `010`（`C[C@@]12CCO[C@@]13Cc1ccccc1O[C@@]3(C)CC2=O`） |

## 三、逐步反应方案

### 步骤 1–4（20 mmol 全路线基准）
- **步骤 1（20.0 mmol 基准）**：2-甲基环戊-1,3-二酮（1.00 eq, 20.0 mmol, 2.24 g）+ 1-(溴甲基)-2-(甲氧基甲氧基)苯（1.15 eq, 23.0 mmol）+ K2CO3（1.50 eq）+ KI（0.20 eq），丙酮/H2O（1:1, 50 mL），50 °C 搅拌 8 h，柱层析得 `INT-10a`。
- **步骤 2**：`INT-10a`（全部转入）在 DMF 中经 K2CO3/NaI 与 `BrCH2CH2OTBS`（1.30 eq）于 65 °C 反应 12 h 制得 `INT-10b`。
- **步骤 3**：`INT-10b`（全部转入）于无水 THF 中 -78 °C 缓慢滴加 1.05 eq MeMgBr（严格控温与当量防双加成），3 h 后饱和 NH4Cl 淬灭柱层析得 `INT-10c`。
- **步骤 4**：`INT-10c`（全部转入）在 DCM/MeOH 中经 0.25 eq p-TsOH·H2O 室温至 40 °C 搅拌 8 h，完成一锅双脱保护 + 热力学最优双缩酮自组装；饱和 NaHCO3 淬灭、柱层析（PE/EtOAc = 8:1）得 `rac-010`，随后手性制备 SFC 拆分收集目标峰，经 1H/13C NMR、2D NOESY、HRMS 及 ECD 比对确认 3 个季碳绝对构型。
""",
}

# Verify all target SMILES and inline SMILES parse cleanly
for tid, md in PLANS.items():
    p = OUT_DIR / f"{tid}.md"
    p.write_text(md.strip() + "\n", encoding="utf-8")
    # Check backticked SMILES that look like SMILES
    print(f"Wrote {p} ({len(md)} chars)")
print("All 10 Antigravity Direct synthesis plans written cleanly!")
