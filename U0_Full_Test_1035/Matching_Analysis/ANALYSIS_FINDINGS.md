# Frozen UMA U0：完整 test-family 分析

本分析使用 1,035 筆 test-family configurations、既有 DFT labels 與已完成的 frozen U0 predictions。資料含 601 筆 H2Cu54、434 筆 Cu54。程式依 source_index 和 force offsets 檢查對齊，並重新計算 energy 與 force MAE。這份分析沒有執行新的模型 inference 或 fine-tuning。

## 圖 1：Energy parity

Raw energy MAE 為 1.271963 eV/config。使用原有 500 筆 training data 擬合的 composition offsets 後，aligned MAE 為 0.648646 eV/config。兩個 composition 的平均 aligned residual 分別為 H2Cu54 +0.643538、Cu54 +0.655720 eV/config，顯示現有 offsets 在此 test cell family 上仍留下正向偏差。Offsets 並未依 test labels 重新擬合。

## 圖 2：Force parity

H-force component MAE 為 0.040542 eV/Å（3,606 components），Cu-force component MAE 為 0.016644 eV/Å（167,670 components）。大範圍的 parity axes 會壓縮接近零的資料，應同時檢視數值誤差及 per-configuration 資料。

## 圖 3：Force outliers

在 601 筆含 H configurations 中，每筆 H-force component MAE 的中位數為 0.025209 eV/Å，90th percentile 為 0.063999 eV/Å。最大的 10 筆構型合計占所有含 H 構型 H 絕對誤差總和的 21.21%。每個含 H 構型都有六個 H force components。完整構型與 source_index 請見 `per_configuration.csv`。

## 圖 4：H geometry

依週期性 minimum-image 距離分組，H–H < 0.9 Å 的 313 筆平均 H-force MAE 為 0.052777 eV/Å；0.9–1.6 Å 的 154 筆為 0.024761；≥1.6 Å 的 134 筆為 0.030100。這是描述性關聯，沒有控制其他結構變數或 force magnitude，不能推定因果。Nearest H–Cu 使用 ASE `find_mic`，並在 10 筆含 H 構型上與舊版 3×3×3 image search 核對一致。

## 圖 5：同 composition relative energy

在同 composition 的兩個 configurations 之間計算所有 unordered pairwise ΔE，H2Cu54 為 180,300 對，pairwise ΔE MAE 為 0.151436 eV；Cu54 為 93,961 對，MAE 為 0.084382 eV。每種 composition 的固定 energy offset 在差值中抵消。Pairs 彼此共用 configurations，並非獨立樣本，也不代表已驗證 diffusion 或 reaction barriers。

## 評估資料限制

此 test family 含先前封存的 200 筆資料，已依使用者要求評估，因而不再是完全未觀察過的 test set。與先前 100-frame validation plots 相比，資料來自不同 cell family、數量也不同。沒有新增訓練。`summary.json` 提供完整數值與方法定義。
