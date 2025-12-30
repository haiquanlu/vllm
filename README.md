# VLLM (MixReasoning)

## Intro
Based on vllm and deepconf PR:
```sh
git clone https://github.com/vllm-project/vllm.git
git fetch origin pull/23201/head:deepconf
git checkout deepconf
LLM_USE_PRECOMPILED=1 pip install --editable .
```

## Modifications
### 1. Change the stop reason to ‘<early_stopping>’
```diff
# vllm/v1/engine/output_processor.py#L421
- f"<gconf<{req_state.logprobs_processor.conf_threshold}>"
+ f"<early_stopping>"
```

### 2. Add double threshold, conf_mode and change stopping logic
```diff
# vllm/v1/engine/logprobs.py#L40-L42
- conf_threshold: Optional[float] 
+ conf_thres_high: Optional[float]
+ conf_thres_low: Optional[float]
+ conf_mode: Optional[str]

# vllm/v1/engine/logprobs.py#L62-L74
-    conf_threshold = request.sampling_params.extra_args.get(
-        "threshold", 17)
+    conf_thres_high = request.sampling_params.extra_args.get(
+        "thres_high", 28)
+    conf_thres_low = request.sampling_params.extra_args.get(
+        "thres_low", 12)
    conf_group_list = deque(maxlen=conf_group_size)
    conf_list = []
+    conf_mode = request.sampling_params.extra_args.get(
+        "mode", "concise")
else:
    conf_group_size = -1
-    conf_threshold = None
+    conf_thres_high = None
+    conf_thres_low = None
+    conf_mode = None

# vllm/v1/engine/logprobs.py#L87-L90
- conf_threshold=conf_threshold,
+ conf_thres_high=conf_thres_high,
+ conf_thres_low=conf_thres_low,
+ conf_group_list=conf_group_list,
+ conf_mode=conf_mode,

# vllm/v1/engine/logprobs.py#L93-L111
def check_conf_stop(self) -> bool:
    """Return True if the confidence window triggers early stopping."""
-   if self.conf_threshold is None:
+   if self.conf_thres_high is None or self.conf_thres_low is None:
        return False
    if self.conf_group_list is None or len(self.conf_group_list) == 0:
        return False
    # Require a full window;
-   # trigger when the moving average is below threshold.
-   return (len(self.conf_group_list) >= self.conf_group_size \
-           and self.conf_grouped / len(self.conf_group_list) \
-               < self.conf_threshold)
+   # trigger when the moving average is below or above threshold.
+   # if self.conf_mode == "concise":
+   #     return (len(self.conf_group_list) >= self.conf_group_size \
+   #             and self.conf_grouped / len(self.conf_group_list) \
+   #                 < self.conf_threshold)
+   elif self.conf_mode == "think":
+       return (len(self.conf_group_list) >= self.conf_group_size \
+           and self.conf_grouped / len(self.conf_group_list) \
+               > self.conf_thres_high) or (len(self.conf_group_list) >= self.conf_group_size \
+           and self.conf_grouped / len(self.conf_group_list) \
+               < self.conf_thres_low)
+   return False
```
