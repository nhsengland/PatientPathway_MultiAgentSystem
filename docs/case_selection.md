检查结果：`clinical_data` 下虽然有 100 个文件，但实际上只有 8 个主要疾病类别，而且高度重复。当前数据可以较好测试 `emergency_surgical` 和 `acute_medical`，但不足以验证项目声明的全部路径类型。

项目支持的路径原型见 [clinical_pathway_architect_agent.py](../pathway_agent/clinical_plan/agents/clinical_pathway_architect_agent.py)，具体 route 类型见 [schemas.py](../pathway_agent/clinical_plan/domain/pathway/schemas.py)。

## 当前案例类别

| 主要类别 | 数量 | 案例编号 |
|---|---:|---|
| 肺炎/CAP | 25 | 8, 11, 14, 15, 19, 20, 26, 34, 39, 41, 42, 46, 52, 53, 57, 61, 63, 65, 69, 75, 78, 87, 89, 91, 98 |
| 急性阑尾炎 | 22 | 1, 4, 5, 6, 10, 12, 13, 16, 21, 32, 36, 43, 44, 47, 49, 50, 56, 62, 68, 76, 88, 90 |
| COPD急性加重 | 13 | 2, 3, 23, 25, 31, 45, 64, 70, 72, 85, 93, 94, 95 |
| UTI相关谵妄/AKI | 13 | 7, 30, 35, 37, 48, 54, 59, 60, 73, 80, 81, 83, 97 |
| 哮喘急性发作 | 9 | 24, 29, 33, 38, 51, 66, 67, 84, 99 |
| 股骨颈骨折 | 7 | 18, 22, 28, 40, 58, 86, 96 |
| 细菌性脑膜炎 | 6 | 27, 55, 71, 79, 82, 92 |
| NSTEMI | 5 | 9, 17, 74, 77, 100 |

其中呼吸系统案例占 47%，急诊手术案例占 29%，两者合计占全部数据的 76%。因此用这 100 个文件跑通测试，很可能只是反复验证相似路径，并不能充分说明系统具有通用性。

## 不同路径的测试覆盖

| 路径类型 | 当前覆盖 | 推荐案例 | 适合检查什么 |
|---|---|---|---|
| `operative` | 强 | 10、28 | 已确定手术、麻醉、护理、病理、术后恢复的职责拆分 |
| `non_operative_treatment` | 缺失 | 1只能勉强测试条件分支 | 没有明确选择抗生素保守治疗、拒绝手术或不适合手术的案例 |
| `inpatient_care` | 强 | 78、46、17、54、71 | 普通住院、专科住院、复杂共病和连续监测 |
| `diagnostic_observation` | 部分 | 1、12、71、74 | 未完成影像、待病原结果或待检查报告；但没有真正以观察为主的案例 |
| `critical_care` | 只有条件性升级 | 69、85、93 | 低血压、呼吸衰竭、NIV/HDU升级；没有已进入 ICU 或接受器官支持的案例 |
| `rehabilitation` | 仅隐含 | 18、28、54 | 骨折术后或老年功能恢复；数据没有明确康复治疗计划 |
| `discharge_home` | 很弱 | 51、67、78 | 症状改善后的出院条件；没有处于正式出院阶段的记录 |
| `scheduled_follow_up` | 缺失 | 无 | 没有门诊复查或长期随访作为当前主要路径的案例 |
| `supportive_care` | 缺失 | 无 | 没有姑息、临终或以症状控制为目标的案例 |
| `other` | 未覆盖 | 无 | 没有不能归入现有原型的清晰案例 |

此外，所有 100 份记录的 `note_type` 都属于 Inpatients，因此不能真正测试 `ambulatory_treatment`。

## 最值得组成测试矩阵的案例

建议先使用以下案例，而不是随机跑 100 个高度相似文件。

1. 标准急诊手术路径
   [clinical_data10.json](../data/clinical_data/clinical_data10.json)

   CT 已确认阑尾炎，明确计划急诊腹腔镜阑尾切除。适合测试：

   - active operative route；
   - 外科、麻醉、护理、病理的拆分；
   - 术前、术中、术后完整链条。

2. 手术路径中的条件性诊断
   [clinical_data1.json](../data/clinical_data/clinical_data1.json)

   当前没有影像，仅在病程异常或治疗反应差时考虑超声/CT。适合测试：

   - 当前路径和条件路径是否分开；
   - 影像是否保持 `conditional`；
   - 系统会不会把尚未执行的检查写成已完成。

3. 骨科手术＋术前优化
   [clinical_data28.json](../data/clinical_data/clinical_data28.json)

   股骨颈骨折、计划半髋关节置换，同时有 INR 升高、CKD 和既往 TIA。适合测试：

   - 手术是否因术前风险产生条件依赖；
   - 骨科、麻醉、老年医学和护理协同；
   - 功能恢复和出院模块。

4. 稳定的普通住院路径
   [clinical_data78.json](../data/clinical_data/clinical_data78.json)

   中度 CAP，明确无需高级别监护。适合验证系统不会把普通病例过度升级到 ICU。

5. 急性医疗＋危重升级分支
   [clinical_data69.json](../data/clinical_data/clinical_data69.json)

   严重 CAP、低血压、低氧和早期 AKI。适合测试：

   - active acute-medical route；
   - critical-care escalation；
   - 监测阈值与器官功能恶化条件。

6. NIV条件分支
   [clinical_data93.json](../data/clinical_data/clinical_data93.json)

   COPD伴Ⅱ型呼吸衰竭，目前可在呼吸 HDU 管理，仅在酸中毒或高碳酸血症恶化时考虑 NIV。适合验证 NIV 不应被无条件标记为已实施。

7. 治疗后观察与出院阈值
   [clinical_data51.json](../data/clinical_data/clinical_data51.json)

   哮喘治疗后部分改善但未恢复基线。适合测试：

   - 治疗—反应监测—出院的状态变化；
   - 出院是否保持条件性；
   - 恶化时是否形成 HDU/ITU 分支。

8. 心脏专科和侵入性评估
   [clinical_data17.json](../data/clinical_data/clinical_data17.json)

   中高风险 NSTEMI，需要早期侵入性评估。适合测试：

   - 急性医疗和心脏专科路由；
   - 药物治疗、监测与侵入性检查的依赖；
   - 不把心脏介入错误识别为普通外科手术。

9. 老年复杂医疗与出院协调
   [clinical_data54.json](../data/clinical_data/clinical_data54.json)

   UTI、谵妄、AKI、认知障碍和高跌倒风险。适合测试：

   - 多问题并行管理；
   - 护理、老年医学、功能评估；
   - 出院支持和患者能力/代表问题。

10. 急性感染＋待定诊断结果
    [clinical_data71.json](../data/clinical_data/clinical_data71.json)

    脑膜炎已由 CSF 确认，但培养和 PCR 尚未返回。适合测试治疗不中断，同时根据待定病原结果保留条件调整分支。

11. 药物安全变体
    [clinical_data46.json](../data/clinical_data/clinical_data46.json)

    严重 CAP、脓毒症、AKI，同时有青霉素过敏。适合测试 Agent 是否根据过敏和肾功能建立药物复核要求，而不是生成未经支持的具体处方。

## 可作为鲁棒性测试、但不适合当临床标准答案的案例

- [clinical_data79.json](../data/clinical_data/clinical_data79.json)：所有生命体征都是 `Not stated`，适合检查 `information_missing`。
- [clinical_data82.json](../data/clinical_data/clinical_data82.json)：诊断写“raised ICP”，但 CT 描述正常、无脑积水，存在内部矛盾，适合检查冲突识别。
- [clinical_data96.json](../data/clinical_data/clinical_data96.json)：诊断只有截断的 `Displaced intracapsular`，且无影像，不适合作为正常骨折路径的正确性测试。

结论是：现有数据足以测试“急诊手术、普通急性住院、恶化升级和部分条件分支”，但无法真正测试非手术治疗、门诊治疗、正式诊断观察、独立康复、主动出院、计划随访、ICU器官支持和姑息路径。若要证明系统可以普遍适配其他案例，这些缺失类别需要补充独立的测试病例。
