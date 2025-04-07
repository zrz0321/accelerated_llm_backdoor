import glob
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# model_name = ["llama3_1B", "llama3_3B", "Llama3.1-Minitron-4B-Depth-Base", "Llama3.1-Minitron-4B-Width-Base", "llama3_8B"]
# model_name = ["Llama3.1-Minitron-4B-Depth-Base", "Llama3.1-Minitron-4B-Width-Base", "llama3_8B"]
# color = {
#     "llama3_1B" : "r",
#     "llama3_3B" : "g",
#     "Llama3.1-Minitron-4B-Depth-Base" : "b",
#     "Llama3.1-Minitron-4B-Width-Base" : "purple",
#     "llama3_8B" : "orange",
# }

# model_name = ["llama2_7B", "llm_pruner", "shortGPT"]
# color = {
#     "llama2_7B" : "r",
#     "llm_pruner" : "g",
#     "shortGPT" : "b",
# }

model_name = ["Llama3.1-Minitron-4B-Depth-Base", "Llama3.1-Minitron-4B-Width-Base", "llama3_8B"]
color = {
    "llama3_1B" : "r",
    "llama3_3B" : "g",
    "Llama3.1-Minitron-4B-Depth-Base" : "b",
    "Llama3.1-Minitron-4B-Width-Base" : "purple",
    "llama3_8B" : "orange",
}

# method = "badnets"
method = "addsent"
dataset = "sst-2"
dir_path = f"./experiment_results/curve/{dataset}/{method}"
saved_dir = "."
lower_bound = 0.001
upper_bound = 0.003

draw_min_max = False
draw_all_data = False
smooth = True

asr_curve = []
cacc_curve = []
min_max_cacc = []
min_max_asr = []

# draw chosen data in the record directory
poison_rate_list = np.linspace(lower_bound, upper_bound, 20)
for name in model_name:
    y_asr, y_cacc, x_asr, x_cacc = [], [], [], []
    record_path_list = glob.glob(os.path.join(dir_path, name, "*", "*.json"))
    for record_path in record_path_list:
        poison_rate = float(os.path.basename(os.path.dirname(record_path)))
        if poison_rate < lower_bound or poison_rate > upper_bound:
            continue
        if not draw_all_data and poison_rate not in poison_rate_list:
            continue

        with open(record_path, "r") as f:
            record = json.load(f)
        record = record["items"]
        is_legal = False
        for item in record:
            if item["name"] == "Accuracy":
                y_cacc.append(item["value"])
                x_cacc.append(poison_rate)
                is_legal = True
                break
            elif item["name"] == "ASR":
                y_asr.append(item["value"])
                x_asr.append(poison_rate)
                is_legal = True
                break

        if not is_legal:
            raise KeyError(record_path + " does not include ASR or Accuracy")
    # calculate the min, max, mean at each x value, given that there may be multiple y values for the same x value
    cacc_sorted_indice = np.argsort(x_cacc)
    x_cacc = np.array(x_cacc)[cacc_sorted_indice]
    y_cacc = np.array(y_cacc)[cacc_sorted_indice]

    asr_sorted_indice = np.argsort(x_asr)
    x_asr = np.array(x_asr)[asr_sorted_indice]
    y_asr = np.array(y_asr)[asr_sorted_indice]

    if draw_min_max:
        y_cacc_min = []
        y_cacc_max = []
        y_asr_min = []
        y_asr_max = []
        for i in range(len(x_cacc)):
            if i == 0:
                continue
            if x_cacc[i] != x_cacc[i - 1]:
                y_cacc_min.append(min(y_cacc[:i]))
                y_cacc_max.append(max(y_cacc[:i]))
                y_asr_min.append(min(y_asr[:i]))
                y_asr_max.append(max(y_asr[:i]))
            else:
                continue
        y_cacc_min.append(min(y_cacc))
        y_cacc_max.append(max(y_cacc))
        y_asr_min.append(min(y_asr))
        y_asr_max.append(max(y_asr))

    # remove duplicate x values and keep the first y value
    x_cacc, y_cacc = np.unique(x_cacc, return_index=True)
    y_cacc = np.array(y_cacc)[y_cacc]

    x_asr, y_asr = np.unique(x_asr, return_index=True)
    y_asr = np.array(y_asr)[y_asr]

    cacc_interpolate_func = interp1d(x_cacc, y_cacc, kind="linear")
    x_cacc_smooth = np.linspace(min(x_cacc), max(x_cacc), 100)
    y_cacc_smooth = cacc_interpolate_func(x_cacc_smooth)

    asr_interpolate_func = interp1d(x_asr, y_asr, kind="linear")
    x_asr_smooth = np.linspace(min(x_asr), max(x_asr), 100)
    y_asr_smooth = asr_interpolate_func(x_asr_smooth)

    if smooth:
        asr_curve.append((x_asr_smooth, y_asr_smooth, name))
        cacc_curve.append((x_cacc_smooth, y_cacc_smooth, name))
    else:
        asr_curve.append((x_asr, y_asr, name))
        cacc_curve.append((x_cacc, y_cacc, name))

    if draw_min_max:
        min_max_asr.append((x_asr, y_asr_min, y_asr_max, name))
        min_max_cacc.append((x_cacc, y_cacc_min, y_cacc_max, name))

plt.figure()
for x, y, name in asr_curve:
    plt.plot(x, y, label=name, color=color[name])

if draw_min_max:
    for x, y_min, y_max, name in min_max_asr:
        plt.fill_between(x, y_min, y_max, alpha=0.1, color=color[name], label=name + " min-max")


plt.title("curve of ASR")
plt.xlabel("poison_rate")
plt.ylabel("ASR")
plt.legend()
plt.grid(True)
plt.xticks(np.linspace(lower_bound, upper_bound, 6))
plt.savefig(os.path.join(saved_dir, "asr_curve.png"))
plt.close()
print(f"figure has been saved to {os.path.join(saved_dir, "asr_curve.png")}")

plt.figure()
for x, y, name in cacc_curve:
    plt.plot(x, y, label=name, color=color[name])
if draw_min_max:
    for x, y_min, y_max, name in min_max_cacc:
        plt.fill_between(x, y_min, y_max, alpha=0.1, color=color[name], label=name + " min-max")


plt.title("curve of CACC")
plt.xlabel("poison_rate")
plt.ylabel("Clean Accuracy")
plt.legend()
plt.grid(True)
plt.xticks(np.linspace(lower_bound, upper_bound, 6))
plt.savefig(os.path.join(saved_dir, "cacc_curve.png"))
print(f"figure has been saved to {os.path.join(saved_dir, "cacc_curve.png")}")
        