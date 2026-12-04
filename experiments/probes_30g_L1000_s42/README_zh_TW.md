# 30-group seed 42 probes

全部 30 個 groups（R0–R9、S0–S9、A0–A9）於 seed 42 各自完成 1,000 updates；每組使用同一 50-frame probe pool，batch size 1，相當於 20 passes。這是 probe，不是全資料 fine-tuning，也未執行 selector 或 force-gradient。輸出在 `runs/probes_30g_L1000_s42/`。

執行固定 Git commit 4449be633b0063cf3e1fd0d236b27b002d8e4e6d（Edmund，使用 team 的既有 probe 實作），config 為 `uma-30g/configs/adapter_selection_30g_L1000.yaml`。同一份 config 中 coefficient_upper_bound=1.0 僅對後續 selector 有關；Vincent 分支 commit 8aac305 改成 10.0，兩種 selector protocol 不能當作相同。此 seed 42 執行不做 selection，合併 seed 41 並選組之前，需核對對方實際 commit、checkpoint、calibration、split、group ordering 和 protocol；不要將不同設定的 selector 結果混用。

U0 checkpoint、calibration、split 的雜湊與先前一致。實機預檢確認 30 組涵蓋和先前六組相同的 adapter sites，總計 343,040 parameters；U0 前 5 筆預測與 Full LoRA 的 U0 參考在容許誤差內。未開啟 test split。

已驗證 30 個 records 各為 seed 42／1000 steps，每個 loss 有限、adapter 存在；每組在 probe_pool、probe_extra_a、probe_extra_b、selector_dev 的 response 都是有限、非零且 frame/atom 索引對齊 U0。`verified_summary.json` 列出每組的 trainable parameters、平均 probe loss、時間及最大相對更新。A1、A2、A0 最大 ||BA||/||W|| 分別約 0.165、0.132、0.129；本次設定不啟用更新幅度上限，較大的更新提示應用 additivity／非線性檢查，但不單獨證明近似失效。

完整保留原始執行 log、預檢 log、manifest、30 組 response 和 adapter。原始 GPU 封存 SHA-256 為 37c05f2b3c5901d8a2f60c7311cbcdb02e66bc7566470469bff3cc2c0dbfffb2。

GitHub 分支中的 `response.npz`、`u0.npz`、train logs、manifest 和 index 可供 selector 讀取；由於 repository 的 `.gitignore` 排除 `*.pt`，各組的完整 adapter 權重和原始輸出另見 GitHub Release `probes-30g-l1000-seed42-4449be6` 的封存。`adapter_path` 在只 checkout 分支時不會指向存在的權重，若要載入 adapter，需另外解壓 Release 封存。
