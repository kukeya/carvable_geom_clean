"""Offline paired comparison for experiment opt03. No solver imports."""
import csv
import hashlib
import json
from pathlib import Path
import pstats
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/'refactor_workspace/opt03'
CASE = 'thingi10k_423069'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def profile(path):
    data = {}
    for i in (1,2,3):
        stats = pstats.Stats(str(path/'baseline'/f'r{i}.prof'))
        for (filename,line,func),(_,count,self_s,cumulative_s,_) in stats.stats.items():
            if '/runtime/solver/' not in filename:
                continue
            key = filename.split('/runtime/solver/')[-1], line, func
            data.setdefault(key,[(0,0.,0.)]*3)[i-1] = count,self_s,cumulative_s
    with (path/'functions.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['path','line','function','calls','self_s','inclusive_s','round1_s','round2_s','round3_s','warm23_s'])
        for key,r in sorted(data.items(),key=lambda kv:-sum(e[2] for e in kv[1][1:])):
            c,s,t = zip(*r)
            writer.writerow([*key,sum(c),sum(s),sum(t),*t,sum(t[1:])])


def compare(path):
    dirs=[p/CASE for p in (ROOT/'refactor_workspace/sync_profile/run3',
                            ROOT/'carvable_geom_wt_collision/runs/opt02_merged',path/'repeat')]
    rec = [read(p/'receipt.json') for p in dirs]
    term = [read(p/'terminal/result.json') for p in dirs]
    hist = [[r['counts'] for r in read(p/'history.json')] for p in dirs]
    times = [r['profile']['timing']['totals'] for r in rec]
    checks = {k:rec[1][k]==rec[2][k] for k in ['config_sha256','threads','input_sha256','seed_sha256','effective_growth']}
    checks.update(counts=hist[1]==hist[2] and len(hist[2])==55,
                  growth=rec[1]['growth_rounds']==rec[2]['growth_rounds']==54,
                  finishing=term[1]['rounds']==term[2]['rounds']==2,
                  accepted=term[2]['accepted'] and term[2]['set_b']['passed']==80016 and term[2]['set_b']['failed']==0,
                  material=term[2]['invariants']['material_max_outside_um']==0,
                  invariants=term[1]['invariants']==term[2]['invariants'],
                  exclusive=not rec[2]['memory']['foreign'] and not rec[2]['memory']['errors'])
    for name in ('final_field.npz','final_visual_mesh.ply','final_setB_samples.npz','D0.npz'):
        checks[name] = sha(dirs[1]/'terminal'/name)==sha(dirs[2]/'terminal'/name)
    for stage in ('plane','stencil','csr','lifetime'):
        checks[stage] = read(path/stage/'arrays.json')==read(path/'baseline/arrays.json')
    timing = rec[2]['profile']['timing']
    checks['top_closure'] = timing['top_ratio'] < .01
    checks['growth_closure'] = timing['growth_ratio'] < .03
    checks['block_io'] = all(io[k] == 0 for io in rec[2]['process_io'].values()
                             for k in ('read_bytes','write_bytes'))
    initial=read(path/'full'/CASE/'receipt.json')
    checks['lifetime_output'] = all(sha(path/'full'/CASE/'terminal'/k)==sha(dirs[2]/'terminal'/k)
                                    for k in ('D0.npz','final_field.npz','final_visual_mesh.ply','final_setB_samples.npz'))
    earlier=read(path/'validated'/CASE/'receipt.json')
    checks['repetition_output'] = all(sha(path/'validated'/CASE/'terminal'/k)==sha(dirs[2]/'terminal'/k)
                                      for k in ('D0.npz','final_field.npz','final_visual_mesh.ply','final_setB_samples.npz'))
    checks['repetition_counts'] = [r['counts'] for r in read(path/'validated'/CASE/'history.json')]==hist[2]
    (path/'paired.json').write_text(json.dumps(checks,indent=2))
    print(checks)
    lines=['# #423069 独占回归','',
           '固定 256³、401 轴、刀具 1/13/21 mm。原版是 5a23c29，直接对照是合并 Step-0 与 P0 的 7458724。P1 使用相同配置、种子和计时边界。两个对照各一次，P1 采用最终提交的第二次独占复验，下文同时报告首测。单件墙钟不含会话准备和事后评测。只对后两版判断几何等价。','',
           '| 模块 | 原版 s | 直接对照 s | P1 s | 对照 / P1 | 原版 / P1 |','|---|---:|---:|---:|---:|---:|']
    keys = ['T_model_total','T_init','T_growth_total','T_collision_optix','T_growth_kernel','T_meshing',
            'T_closing','T_growth_unaccounted','T_step0','T_finishing','T_internal_verify','session_cold_startup_s','io_and_eval_s']
    with (path/'comparison.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['stage','original','7458724','P1','7458724/P1','original/P1'])
        for key in keys:
            a,b,c = (t[key] for t in times)
            w.writerow([key,a,b,c,b/c,a/c])
            lines.append(f'| {key} | {a:.4f} | {b:.4f} | {c:.4f} | {b/c:.3f} | {a/c:.3f} |')
    lines+=['','| 版本 | 生长 | V6 | Set B | 最大正值 µm | NVML 进程树 GiB | 顶层残差占比 | 生长未归类 | 块读 / 写 B |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r,t in zip(('原版','7458724','P1'),rec,term):
        p=r['profile']['timing']
        io=r['process_io'].values()
        b=t['set_b']
        lines.append(f"| {name} | {r['growth_rounds']} | {t['rounds']} | {b['passed']}/{b['passed']+b['failed']} | {t['invariants']['material_max_outside_um']} | {r['memory']['nvml_process_tree_gib']:.3f} | {p['top_ratio']:.5%} | {p['growth_ratio']:.5%} | {sum(i['read_bytes'] for i in io)} / {sum(i['write_bytes'] for i in io)} |")
    lines+=['','## 直接对照检查','',
            '下表比较 7458724。子目录下自动生成的 equivalence.json 仍比较更早的 52 轮历史网格，保留该结果以说明版本差异。块读写为主进程与两个服务的 Linux 计数增量，包含可能的换页。','']
    lines += [f"- {k} {'PASS' if v else 'FAIL'}" for k,v in checks.items()]
    lines+=['','## 函数级诊断','',
            '见 [逐函数计时](functions.csv)。行号相对 7458724 的 runtime/solver。cProfile 仅覆盖前三轮生长计算范围。下表列出不同顶层调用，按第 2 和第 3 轮合计排序，子调用耗时已含在父函数内。首轮包含首次编译。剖析有额外开销，不用于计算正式提速。','',
            '| 基准路径及函数 | 第 1 轮 s | 第 2 轮 s | 第 3 轮 s | 三轮合计 s | 主导工作 |','|---|---:|---:|---:|---:|---|']
    reasons = {'extend':'零面投影、邻接查询和界面梯度',
               'kernels':'重复 libigl 底面投影和虚拟源附加',
               'refresh_sources':'同一底面投影、图传播及记忆刷新',
               'step':'场维护、记忆输运及融合光顺',
               'apply_pressure':'压力补偿与支持域整理'}
    selected={('accelerated_growth.py','extend'),('base_domain.py','kernels'),('base_domain.py','refresh_sources'),('flow_flat.py','step'),('accelerated_growth.py','apply_pressure')}
    with (path/'functions.csv').open() as f:
        for r in csv.DictReader(f):
            if (Path(r['path']).name,r['function']) in selected:
                lines.append(f"| {r['path']} L{r['line']} {r['function']} | "+' | '.join(f"{float(r[k]):.3f}" for k in ('round1_s','round2_s','round3_s','inclusive_s'))+' | '+reasons[r['function']]+' |')
    lines+=['','速度延拓的主要子调用为零面投影，涉及网格界面单侧梯度和曲面节点查询。内核构造与压力刷新会重复投影采样时已有的底面点。本次只复用同一网格同一坐标的结果。图对象已按版本复用，但原先逐片创建字典并再次打包。新实现用同一份压缩索引服务速度延拓、压力刷新和局部支持域，加入虚拟源后重建。梯度与最近节点循环通过 Numba 串行编译，禁用 fastmath，未引入新的并行归约。','',
            '独立探针以合并版的 25 项哈希为每轮直接对照，另比对本次原始代码测得的三项记忆数组。G0 至 G3 共 112 项。单测覆盖三线性采样、方向并列、虚拟源加入、最近点复用与失配回退。']
    lines += ['', '## 资源复核', '',
              f"第一次完整运行用时 {initial['profile']['solver_s']:.2f} s，峰值 {initial['memory']['nvml_process_tree_gib']:.3f} GiB。主进程 PyTorch 分配峰值与直接对照相同，但距离缓存和持有者形成强引用环。将回指改为弱引用后，重新执行三轮与完整验证。上表按这个最终提交的实测结果报告。第一次运行保留在 full 目录，最终提交首次验证在 validated 目录，复验在 repeat 目录。",
              f"相同计算代码 c05c440 首测为 {earlier['profile']['solver_s']:.3f} s，P1 模块 {earlier['profile']['T_growth_kernel']:.3f} s，显存 {earlier['memory']['nvml_process_tree_gib']:.3f} GiB。收尾服务有 {earlier['process_io']['finishing']['read_bytes']} B 块读取和 0 次读系统调用。进程计数不能唯一确定读取来源。两次均保留实测时间，未扣减任何换页或读写时间。",
              '', '## 时间归属', '',
              '底面投影复用同时减少了 P1 中两次 libigl 查询和观测阶段一次查询，因此碰撞阶段也有收益。碰撞核、闭运算公式及 CPU 线程设置没有变化。表面图由原始标量场的零交点生成，不能直接用展示网格的法向替换。原来同一场的 get_surface_graph 已经有按版本的缓存，重复成本来自邻接索引重排和逐片查询。',
              '', '第 2–3 轮累计，project_to_zero 为 7.066 s，surface_node_ids 为 2.779 s，_make_patch_nodes 为 2.538 s，cKDTree.query 为 0.694 s。压力延拓的 GPU 包装 extend16 共 0.142 s，局部尺度 scale_geometry 共 0.064 s。真实路径使用 flow_flat.step，未调用 cumulative_energy.regularize。没有独立改变 IGL 线程数，也没有测得可单独归因于 IGL 线程限制的加速比。']
    (path/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    target=Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT
    profile(target)
    if (target/'repeat'/CASE/'receipt.json').exists():
        compare(target)
