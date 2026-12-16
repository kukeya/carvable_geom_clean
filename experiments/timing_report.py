"""Produce a Markdown audit from immutable per-model records. No GPU work."""
from pathlib import Path
import json
import statistics
import sys

GROWTH = ('T_collision_optix', 'T_growth_kernel', 'T_closing', 'T_meshing',
          'T_growth_unaccounted')
ITEMS = ('T_model_total', 'T_init', 'T_growth_total', *GROWTH, 'T_step0',
         'T_finishing', 'T_internal_verify', 'io_and_eval_s', 'session_cold_startup_s')


def report(folder):
    receipt = json.loads((folder/'receipt.json').read_text())
    result = json.loads((folder/'terminal/result.json').read_text())
    eq = json.loads((folder/'equivalence.json').read_text())
    audit = receipt['profile']['timing']
    times = audit['totals']
    total = times['T_model_total']
    growth = times['T_growth_total']
    mem = receipt['memory']
    rounds = [row['round_total'] for row in audit['rounds']]
    n = len(rounds)
    k = n // 4
    lines = [
        f"# 单卡同步计时审计 · {receipt['model']}", "",
        f"{receipt['gpu']}。设备记录依次给出 UUID、型号、启动前已用 MiB 和利用率百分比。",
        "", "线程设置为 " + "，".join(f"{a}={b}" for a,b in receipt['threads'].items()) + "。",
        "", f"配置 SHA-256 为 `{receipt['config_sha256']}`。预热使用 {receipt['warmup']['faces']} 面合成体。正式求解共 {n} 轮生长和 {result['rounds']} 轮局部收尾，保留第一轮。",
        "", f"PyTorch 已分配和保留峰值分别为 {mem['torch_allocated_gib']:.3f} 和 {mem['torch_reserved_gib']:.3f} GiB。NVML 每约 50 ms 采样，共 {mem['samples']} 次，主进程与进程树峰值分别为 {mem['nvml_self_gib']:.3f} 和 {mem['nvml_process_tree_gib']:.3f} GiB。外部计算进程 {mem['foreign']}，采样异常 {len(mem['errors'])} 次。",
        "", "## 同步墙钟", "",
        "| 模块 | 秒 | 占单件 | 占生长 |", "|---|---:|---:|---:|"]
    for key in ITEMS:
        sec = times[key]
        model_share = '排除' if key.endswith('_s') else f'{100*sec/total:.4f}%'
        growth_share = f'{100*sec/growth:.4f}%' if growth and key in (*GROWTH,'T_growth_total') else '—'
        lines.append(f'| {key} | {sec:.6f} | {model_share} | {growth_share} |')
    lines += ["", "各子段按独占时间累加。初始化含初次观测。碰撞含加速结构更新和整刀检测。提面含两次 fVDB 提取、观测面生成、表面采样和局部几何估计。闭运算包含主机与设备间传输。内部验收从收尾时长中扣除。外部评测和导出单列，最终收据及本报告写入不计。",
              "", f"顶层残差 {audit['top_residual']:.6f} s，绝对占比 {100*audit['top_ratio']:.5f}%（{audit['top_status']}，阈值 1%）。生长未归类绝对占比 {100*audit['growth_ratio']:.5f}%（{audit['growth_status']}，阈值 3%）。",
              "", "## 分段实测", "", "| 轮段 | 起止轮次 | 单轮均值 s |", "|---|---:|---:|"]
    for label,i,j in [('首轮',0,1),('前 25%',0,k),('中间 50%',k,n-k),('后 25%',n-k,n),('末轮',n-1,n)]:
        if j>i:
            lines.append(f'| {label} | {i+1}–{j} | {statistics.mean(rounds[i:j]):.4f} |')
    hot = sorted((*GROWTH[:-1],'T_init','T_step0','T_finishing','T_internal_verify'),key=times.get,reverse=True)
    lines += ["", "## 耗时前三项", "", "、".join(f"{key}（{times[key]/total:.2%}）" for key in hot[:3]) + "。",
              "", f"闭运算在主进程中执行了 {receipt['worker_requests']} 次。每轮进程重启和 IPC 均为 0。种子与收尾的独立服务不属于闭运算。",
              "", "## 黄金基线", "", "| 项目 | 黄金 | 本次 |", "|---|---:|---:|"]
    for key,label in [('rounds','生长轮次'),('accepted','验收'),('failed','Set B 失败'),('net_mm3','净增体积 mm³')]:
        lines.append(f"| {label} | {eq['old_'+key]} | {eq['new_'+key]} |")
    lines += ["", f"种子逐位相同 {eq['seed_exact']}。双向最大偏差区间 [{eq['lower_mm']}, {eq['upper_mm']}] mm，门槛 0.0001 mm，判定 {eq['geometry']}。净增体积相对偏差 {eq['net_error_pct']}%，门槛 0.01%。总门禁 {'PASS' if eq['passed'] else 'FAIL'}。",
              "", f"首个计数差异 `{eq['first_count_difference']}`。",
              "", "## 计时边界", "", f"主进程块设备读写计数增量分别为 {receipt['main_io']['read_bytes']} 与 {receipt['main_io']['write_bytes']} 字节。运行时中间文件通过 /dev/shm 交换。主进程计数无法证明子进程和缓存命中的逻辑文件访问为零。"]
    if 'process_io' in receipt:
        lines += ["", "| 进程 | 块设备读取 B | 块设备写入 B |", "|---|---:|---:|"]
        for name,io in receipt['process_io'].items():
            lines.append(f"| {name} | {io['read_bytes']} | {io['write_bytes']} |")
        lines.append("")
        lines.append("读写计数来自 Linux 进程统计，可能包含换页。它与应用层读写字节数有不同含义。")
    if k:
        lines += ["", "## 生长阶段随轮次的变化", "",
                  "| 模块 | 前段均值 s | 后段均值 s |", "|---|---:|---:|"]
        for name in GROWTH:
            early,late = [statistics.mean(row[name] for row in part)
                          for part in (audit['rounds'][:k],audit['rounds'][-k:])]
            lines.append(f"| {name} | {early:.4f} | {late:.4f} |")
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    print(report(Path(sys.argv[1])), end='')
