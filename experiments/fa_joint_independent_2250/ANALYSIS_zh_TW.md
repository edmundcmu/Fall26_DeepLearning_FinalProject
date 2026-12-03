# FA-JOINT 與 FA-Independent 實驗分析

兩種 selector 都完成 probes 和 12 epochs 的正式訓練，使用 2,250 training frames、相同 seed 41 與 466 checkpoint_val frames。兩者選中完全相同的四組 R_early、R_late、A_early、A_late，共 143,360 trainable parameters；因此這次無法從訓練表現比較兩種選組方法的優劣。兩次執行的 27,000 筆 frame 順序一致；最終最佳 checkpoint 的 energy 和 force 預測最大差異分別約 1.78e-6 eV 和 5.72e-6 eV/Å。結果非常接近但不是 bitwise 相同。

## 與其他方法比較

| 方法 | Normalized objective | aligned energy MAE (eV/config) | raw energy MAE (eV/config) | H force MAE (eV/Å) | Cu force MAE (eV/Å) |
|---|---:|---:|---:|---:|---:|
| Frozen U0 | 0.880110 | 0.526610 | 1.399390 | 0.037187 | 0.019538 |
| Full LoRA | 0.024036 | 0.095290 | 1.520000 | 0.008338 | 0.004052 |
| FA-JOINT | 0.022790 | 0.091704 | 1.523143 | 0.008635 | 0.004121 |
| FA-Independent | 0.022790 | 0.091704 | 1.523143 | 0.008635 | 0.004121 |

五個 Random LoRA 的逐次結果在 `analysis/comparison.csv`。Random 3 和 Random 5 的 normalized objective 分別為 0.021723 和 0.022053，均低於 FA 的 0.022790；Random 1、2、4 則較高。不要由此宣稱 FA 一定優於隨機選組。五個 random masks 使用相同 seed 41，並從 11 個 budget 下 inclusion-maximal subsets 不重複抽取；這不是五個獨立訓練 seed。

兩個 FA 的 aligned energy MAE 較 Full LoRA 小，但兩種 force MAE 較 Full LoRA 高；這些數字來自 checkpoint selection 使用的 validation set，不足以宣稱泛化或顯著優勢。兩個 FA 的 raw energy MAE 反而高於 U0，不能把 aligned energy 的改善說成原始總能量改善。Aligned energy 使用從 2,250 筆 training frames 的 U0 residuals 算出的固定 composition offsets。

## 圖表說明

- `analysis/01_validation_curves.png`：24 個 validation 點。兩條 FA 曲線非常接近，因為選到相同 mask 和 seed；兩個方法的最佳 checkpoint 都是最後一步 27,000，故不能證明已收斂。
- `analysis/02_metric_comparison.png`：以同一 validation split 比較 U0、Full、五個 Random 和兩個 FA。橘色五個 bars 是不同 mask；綠色與紫色不是兩個不同 mask。
- `analysis/03_residual_distributions.png`：對照 aligned energy 和 H／Cu force residual 分布，可觀察偏差及尾端，不能只依平均值判斷。
- `analysis/04_energy_parity.png`：Full 和兩個 FA 的 aligned energy 與 DFT 參考值比較，對角線代表完全一致。

## Selector 程序與限制

每個 candidate group 在 50 筆 probe_pool 分別訓練 50 steps；六組各使用 probe seed 41 和 42，共 12 個 probe。主要選組採 seed 41，在 probe_pool fit response coefficients，並在獨立的 466-frame selector_dev 計算選組評分；另外的 50／100／150-frame sensitivity 與 bootstrap 存在 `runs/selection/`。三個 probe blocks 都包含於最終 training set，selector_dev 與 checkpoint_val 不重疊。

選中四組的擬合係數全達上界 1，代表受限擬合發生邊界飽和；需作敏感度與 additive-response 檢驗，不能把 surrogate score 直接當成模型性能，也不能單靠這次結果證明 FA-JOINT 的互補性優勢。這些設定原在專案 config 中標為 proposed；應向團隊確認是否接受本次 protocol。六組成本、資料、模型、calibration 雜湊及非零 response 已在 `runs/probe_integrity.log` 核對。

本次沒有開啟 1,035-frame test set，但專案先前已在該 test family 上評估過 frozen U0，所以它不是完全未曾接觸的測試資料。每種方法只用 final training seed 41，無法估計訓練 seed 的不確定性。預訓練 UMA checkpoint 未打包；其 SHA-256 為 c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68。
