# -*- coding: utf-8 -*-
"""
RL Training Script with Multi-Process Support and Pre-trained Segmentation Weights

Usage: python train.py --config hyper.json

Features:
- Multi-process parallel environment interaction
- Automatic loading of pre-trained segmentation weights
- Support for three training modes: Full / Freeze / Drafter (Scratch)
- Domain randomization for sim-to-real transfer
"""

from agents.ppo import Agent, ReplayData, ExperimentReplayBuffer
from networks.networks import MODEL_MAPPING
from networks.segmentation_ac import BaseSegACNetwork
import matplotlib.pyplot as plt
from envs.guide_sim_soft_task_ver import GuidewireEnv
from envs.metadata import GuideSimMetadata, HyperParams
from torch.utils.tensorboard import SummaryWriter
import torch
import torchvision.transforms as transforms
import numpy as np
import random
import os
from tqdm import tqdm
import logging
import time
import torch.multiprocessing as mp
import queue
import json
import argparse

# 日志模块初始化
log_format = "[%(filename)s:%(lineno)d][%(levelname)s] %(message)s"
logger = logging.getLogger(__name__)
current_time = time.strftime("%m-%d_%H-%M", time.localtime())


class SubEnv:
    """
    管理每个独立进程中的游戏环境
    每个进程会维护n个环境
    通过传入的tasks列表来创建环境
    环境使用串行方式来执行
    """
    def __init__(self, tasks, hyper_params: HyperParams):
        self.tasks = tasks
        self.envs = [GuidewireEnv(task, hyper_params=hyper_params) for task in tasks]
        self.dones = [False for _ in range(len(tasks))]
        self.hyper_params = hyper_params
        self.last_states = []  # 保存上一帧的状态，用于buffer的对齐
        self.episode_buffer = [ReplayData() for _ in range(len(tasks))]
        self.replay_buffer = ExperimentReplayBuffer()
        self.need_reset = [False for _ in range(len(tasks))]
        self.finished_steps = [0 for _ in range(len(tasks))]
        self.finished_rewards = [0 for _ in range(len(tasks))]

    # 重启环境
    def reset(self, transfrom: transforms.Compose) -> np.ndarray:
        """对每个子环境重置并且收集状态"""
        self.last_states = []
        states = None
        for k, env in enumerate(self.envs):
            s = env.reset()
            self.last_states.append(s)
            if states is None:
                states = np.zeros((len(self.tasks), *s.shape))
            states[k, ...] = s
            self.episode_buffer[k].clear()
        self.dones = [False for _ in range(len(self.tasks))]
        self.need_reset = [False for _ in range(len(self.tasks))]
        self.finished_steps = [0 for _ in range(len(tasks))]
        self.finished_rewards = [0 for _ in range(len(tasks))]
        # 域随机化
        states = transfrom(
                torch.tensor(states, dtype=torch.uint8))
        states = states.numpy()
        self.replay_buffer.clear()

        return states

    # 环境执行一步
    def step(self, actions: list[int],
             probs: list[float],
             values: list[float],
             transfrom: transforms.Compose):
        """对每个子环境串行执行操作并且收集状态"""
        states = []

        for k, env in enumerate(self.envs):
            if not self.need_reset[k]:  # 没有结束过
                s_next, r, d, _ = env.step(actions[k])
                self.episode_buffer[k].pack_step_data(self.last_states[k],
                                                    actions[k],
                                                    probs[k],
                                                    r,
                                                    values[k],
                                                    d)
                # 域随机化
                s_next = transfrom(
                        torch.tensor(s_next, dtype=torch.uint8))
                s_next = s_next.numpy()

                # 策略是如果结束了，打包状态
                # 只存取第一次完成的轨迹，后面的轨迹就不存了，减少简单任务的数据出现在buffer中的比例
                if d:
                    logging.info(f"[SubEnv]: {self.tasks[k]} finished at {env.now_step} steps. ")
                    self.finished_steps[k] = env.now_step
                    self.finished_rewards[k] = r
                    self.replay_buffer.pack_episode_data(self.episode_buffer[k],
                                                            self.hyper_params.lambda_,
                                                            self.hyper_params.gamma)
                    self.need_reset[k] = True
            else:  # 已经结束过了，直接返回最后的状态
                s_next = self.last_states[k]

            states.append(s_next)
        self.last_states = states
        return np.array(states)

    def evaler(self, agent: Agent, transfrom: transforms.Compose):
        """评估模型，对所有的子环境都进行完整交互并且返回消耗步数和奖励"""
        agent.ac_model.eval()
        states = self.reset(transfrom)
        rewards = []
        steps = []
        out_states = []
        for k, env in enumerate(self.envs):
            num_steps = 0
            for _ in range(self.hyper_params.max_steps):
                a, _, _ = agent.desision(states[k])
                state, reward, done, _ = env.step(a)

                # 域随机化
                state = transfrom(
                    torch.tensor(state, dtype=torch.uint8))
                state = state.numpy()
                # 回到numpy
                states[k] = state

                num_steps += 1
                if done:
                    logging.info(f"[eval] ID {k}: {env.task_path} done.")
                    logging.info(f"\treward: {reward}, steps: {num_steps}")
                    rewards.append(reward)
                    steps.append(num_steps)
                    out_states.append(state)
                    break
        return out_states, np.mean(steps), np.mean(rewards)

    @property
    def states(self):
        return np.array(self.last_states)


class SubEnvMP:
    """多进程环境管理器"""
    def __init__(self,
                tasks_lst: list,
                hyper_params: HyperParams):
        self.hyper_params = hyper_params
        num_process = hyper_params.num_processes
        assert len(tasks_lst) >= num_process, f"任务数量 ({len(tasks_lst)}) 少于进程数量 ({num_process}) "
        self.num_process = num_process
        self.tasks_per_process = []
        self.replay_buffer = ExperimentReplayBuffer()
        self.split_idx = []
        start = 0
        self.tasks_process_order = []
        for i in range(num_process):
            # 将任务列表 tasks_lst 按照进程数 num_process 进行分割
            # tasks_lst[i::num_process] 表示从索引 i 开始，每隔 num_process 个元素取一个元素
            self.tasks_per_process.append(tasks_lst[i::num_process])
            self.tasks_process_order += tasks_lst[i::num_process]
            self.split_idx.append(
                (start, start+len(tasks_lst[i::num_process]))
            )
            start += len(tasks_lst[i::num_process])

            logging.info(f"[SubEnvMP] process_split_{i} ({len(tasks_lst[i::num_process])}): {tasks_lst[i::num_process]}")
        # 初始化管道, 使用zip函数将每个进程的管道对分开
        # main2sub用于主进程发送数据到子进程
        # sub2main用于子进程发送数据到主进程
        self.pipe_main2sub, self.pipe_sub2main = \
            zip(*[mp.Pipe() for _ in range(num_process)])

        # 保存进程对象用于监控
        self.processes = []
        for index in range(num_process):
            process = mp.Process(target=self.process_run,
                                 args=(index, self.tasks_per_process[index], hyper_params))
            process.start()
            self.processes.append(process)


    def step(self, acts: list[int],
             probs: list[float],
             values: list[float],
             timeout: float = 60.0
             ):
        d_per_process = []

        for i, (s, e) in enumerate(self.split_idx):
            a = acts[s:e]
            p = probs[s:e]
            v = values[s:e]
            self.pipe_main2sub[i].send(("step", (a, p, v)))

        for i in range(self.num_process):
            # 使用 poll() 实现超时机制
            if not self.pipe_main2sub[i].poll(timeout):
                # 检查子进程是否还活着
                if not self.processes[i].is_alive():
                    raise RuntimeError(f"SubProcess {i} died unexpectedly")
                raise TimeoutError(f"SubProcess {i} did not respond within {timeout} seconds")

            d = self.pipe_main2sub[i].recv()
            if isinstance(d, dict) and d.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {d.get('message')}")
            d_per_process.append(d)
        states = np.concatenate(d_per_process, axis=0)
        return states

    def eval(self, agent: Agent):
        '''
        return:
            states: np.ndarray, finished_steps: list[int], finished_rewards: list[float]
        '''
        states = self.reset()
        logging.info(f"[Main] start eval")
        agent.ac_model.eval()
        finished_steps = []
        finished_rewards = []
        with torch.no_grad():
            for _ in tqdm(range(self.hyper_params.max_steps)):
                batch_a_tensor, batch_p_tensor, batch_v_tensor, _ = agent.batch_desision(states)
                batch_a = batch_a_tensor.squeeze(1).tolist()
                batch_p = batch_p_tensor.squeeze(1).tolist()
                batch_v = batch_v_tensor.squeeze(1).tolist()
                states = self.step(batch_a, batch_p, batch_v)
        for i in range(self.num_process):
            self.pipe_main2sub[i].send(("get_eval_msg", None))
            result = self.pipe_main2sub[i].recv()
            if isinstance(result, dict) and result.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {result.get('message')}")
            _steps, _rewards = result
            finished_steps += _steps
            finished_rewards += _rewards
        return states, finished_steps, finished_rewards

    def get_eval_msg(self, timeout: float = 60.0):
        '''
        直接从环境收集上次的运行信息, 避免重复eval
        return:
            states: np.ndarray, finished_steps: list[int], finished_rewards: list[float]
        '''
        finished_steps = []
        finished_rewards = []
        states = []
        for i in range(self.num_process):
            self.pipe_main2sub[i].send(("get_eval_msg", None))
            # 使用 poll() 实现超时机制
            if not self.pipe_main2sub[i].poll(timeout):
                if not self.processes[i].is_alive():
                    raise RuntimeError(f"SubProcess {i} died unexpectedly during get_eval_msg")
                raise TimeoutError(f"SubProcess {i} did not respond within {timeout} seconds during get_eval_msg")

            result = self.pipe_main2sub[i].recv()
            if isinstance(result, dict) and result.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {result.get('message')}")
            _steps, _rewards = result
            finished_steps += _steps
            finished_rewards += _rewards
            self.pipe_main2sub[i].send(("get_states", None))

            # 使用 poll() 实现超时机制
            if not self.pipe_main2sub[i].poll(timeout):
                if not self.processes[i].is_alive():
                    raise RuntimeError(f"SubProcess {i} died unexpectedly during get_states")
                raise TimeoutError(f"SubProcess {i} did not respond within {timeout} seconds during get_states")

            _states = self.pipe_main2sub[i].recv()
            if isinstance(_states, dict) and _states.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {_states.get('message')}")
            states += _states
        return np.array(states), finished_steps, finished_rewards


    def reset(self, timeout: float = 60.0):
        logging.info(f"[Main] reset")
        states_per_process = []
        for i in range(self.num_process):
            self.pipe_main2sub[i].send(("reset", None))
        for i in range(self.num_process):
            # 使用 poll() 实现超时机制
            if not self.pipe_main2sub[i].poll(timeout):
                if not self.processes[i].is_alive():
                    raise RuntimeError(f"SubProcess {i} died unexpectedly during reset")
                raise TimeoutError(f"SubProcess {i} did not respond within {timeout} seconds during reset")

            states = self.pipe_main2sub[i].recv()
            if isinstance(states, dict) and states.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {states.get('message')}")
            states_per_process.append(states)

        states = np.concatenate(states_per_process, axis=0)
        return states

    def process_run(self, index, tasks, hyper_params: HyperParams):
        # tasks里面装的是路径
        logger.info(f"[SubEnvMP] start sub process: {index}")
        se = SubEnv(tasks, hyper_params)
        try:
            while True:
                request, datas = self.pipe_sub2main[index].recv()
                if request == "step":
                    batch_a, batch_p, batch_v = datas
                    states = se.step(batch_a, batch_p, batch_v, transform_domain)
                    self.pipe_sub2main[index].send(states)
                elif request == "reset":
                    states = se.reset(transform_domain)
                    self.pipe_sub2main[index].send(states)
                elif request == "get_replay_buffer":
                    logging.info(f"[SubEnvMP {index}] get_replay_buffer {len(se.replay_buffer)}")
                    self.pipe_sub2main[index].send(se.replay_buffer)
                    se.replay_buffer.clear()
                elif request == "get_eval_msg":
                    self.pipe_sub2main[index].send((se.finished_steps, se.finished_rewards))
                elif request == "get_states":
                    self.pipe_sub2main[index].send(se.last_states)
        except Exception as e:
            error_msg = f"[SubEnvMP {index}] Fatal error in subprocess: {type(e).__name__}: {str(e)}"
            logger.error(error_msg)
            # 发送错误标记给主进程
            self.pipe_sub2main[index].send({"__error__": True, "message": error_msg, "type": type(e).__name__})

    def replay_buffer_collect(self, timeout: float = 60.0):
        for i in range(self.num_process):
            self.pipe_main2sub[i].send(("get_replay_buffer", None))
        for i in range(self.num_process):
            # 使用 poll() 实现超时机制
            if not self.pipe_main2sub[i].poll(timeout):
                if not self.processes[i].is_alive():
                    raise RuntimeError(f"SubProcess {i} died unexpectedly during replay_buffer_collect")
                raise TimeoutError(f"SubProcess {i} did not respond within {timeout} seconds during replay_buffer_collect")

            replay_buffer = self.pipe_main2sub[i].recv()
            if isinstance(replay_buffer, dict) and replay_buffer.get("__error__"):
                raise RuntimeError(f"SubProcess {i} error: {replay_buffer.get('message')}")
            self.replay_buffer += replay_buffer

    def cleanup(self):
        """清理所有子进程"""
        logging.info("[Main] Cleaning up subprocesses...")
        for i, proc in enumerate(self.processes):
            if proc.is_alive():
                logging.info(f"[Main] Terminating subprocess {i}")
                proc.terminate()
        # 等待进程结束
        for i, proc in enumerate(self.processes):
            proc.join(timeout=5)
            if proc.is_alive():
                logging.warning(f"[Main] Force killing subprocess {i}")
                proc.kill()
        logging.info("[Main] Cleanup completed")


def img_ploter(states: np.ndarray, titles: list = None) -> plt.Figure:
    """将状态画成图，用于暂存到tensorboard中"""
    num_figs = 0
    if isinstance(states, np.ndarray):
        num_figs = states.shape[0]
    elif isinstance(states, list):
        num_figs = len(states)
    num_rows = num_figs // 5 + 1
    # 生成5列n行的子图
    fig, axs = plt.subplots(num_rows, 5, figsize=(15, num_rows*3))
    now_row = 0
    for i, state in enumerate(states):
        title = titles[i] if titles else f"Task {i}"
        # 每5个子图后换行
        if num_rows == 1:
            axs[i % 5].imshow(state[0] if state.shape[0] == 1 else state, cmap="gray")
            axs[i % 5].axis('off')
            axs[i % 5].set_title(title)
        else:
            axs[now_row, i % 5].imshow(state[0] if state.shape[0] == 1 else state, cmap="gray")
            axs[now_row, i % 5].axis('off')
            axs[now_row, i % 5].set_title(title)
        if i % 5 == 4:
            now_row += 1
    return fig


# 定义转换管道，包括域随机化
transform_domain = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomVerticalFlip(p=0.5),  # 随机垂直翻转
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),  # 随机改变颜色属性
    transforms.RandomResizedCrop(size=(256, 256), scale=(0.75, 1.0)),  # 随机裁剪并调整大小
    transforms.RandomRotation(degrees=5),  # 随机旋转（轻微）
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1, 1]之间
])

# 无域随机化的普通转换管道
transform_norm = transforms.Compose([
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化到[-1, 1]之间
])


def _sortfunc(name: str):
    return int(name.split(".")[-2])


def create_model_with_pretrained(model_name: str, hyper: HyperParams):
    """
    创建模型，自动处理预训练权重加载

    Args:
        model_name: 模型名称 (支持 SEG_UNET_AC, SEG_UNET_AC_FREEZE, SEG_UNET_AC_DRAFTER 等)
        hyper: 超参数

    Returns:
        model: 创建好的模型
    """
    # 检查是否是分割基础的模型
    if model_name.startswith("SEG_"):
        # 分割基础模型需要特殊处理预训练权重
        logging.info(f"Creating segmentation-based model: {model_name}")

        # 从模型名称解析参数
        # 格式: SEG_{ARCH}_AC 或 SEG_{ARCH}_AC_FREEZE 或 SEG_{ARCH}_AC_DRAFTER
        parts = model_name.split("_")
        if len(parts) < 3:
            raise ValueError(f"Invalid segmentation model name: {model_name}")

        # 获取基础架构名称 (unet, fcnlite, mobilenetv2, deeplabv3plus, swinunet)
        arch = parts[1].lower()

        # 获取训练模式 (AC, AC_FREEZE, AC_DRAFTER)
        mode = "_".join(parts[2:]).lower()

        # 构建 checkpoint 路径
        checkpoint_path = None
        if "drafter" not in mode:  # Drafter 版本不加载预训练权重
            # 尝试从 1_segmentation/checkpoints 加载（开源版本目录结构）
            seg_checkpoint_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "1_segmentation", "checkpoints"
            )
            seg_checkpoint_dir = os.path.normpath(os.path.abspath(seg_checkpoint_dir))

            if os.path.exists(seg_checkpoint_dir):
                checkpoint_path = seg_checkpoint_dir
                logging.info(f"Will try to auto-load checkpoint from: {seg_checkpoint_dir}")
            else:
                logging.warning(f"Segmentation checkpoint directory not found: {seg_checkpoint_dir}")
                logging.info("Model will be initialized with random weights.")

        # 创建模型实例
        model = MODEL_MAPPING[model_name](
            input_channels=hyper.img_size[0] if hasattr(hyper, 'img_size') else 1,
            act_num=5,
            checkpoint_path=checkpoint_path
        )

        # 打印加载信息
        if hasattr(model, 'ac_network'):
            encoder = model.ac_network.encoder
            total_params = sum(p.numel() for p in model.parameters())
            encoder_params = sum(p.numel() for p in encoder.parameters())
            logging.info(f"Model created: {model_name}")
            logging.info(f"  Total parameters: {total_params:,}")
            logging.info(f"  Encoder parameters: {encoder_params:,}")
            logging.info(f"  Mode: {mode}")

        return model
    else:
        # 普通模型直接创建
        logging.info(f"Creating standard model: {model_name}")
        model = MODEL_MAPPING[model_name]()
        total_params = sum(p.numel() for p in model.parameters())
        logging.info(f"Model created: {model_name}")
        logging.info(f"  Total parameters: {total_params:,}")
        return model


def main():
    parser = argparse.ArgumentParser(description="RL Training with Multi-Process and Pre-trained Weights")
    parser.add_argument("--config", type=str, default="hyper.json",
                        help="Path to hyperparameters config file (default: hyper.json)")
    args = parser.parse_args()

    # 加载超参数
    hyper = HyperParams()
    if os.path.exists(args.config):
        hyper.load_from_json(args.config)
        print(f"Loaded hyperparameters from {args.config}")
    else:
        print(f"Config file {args.config} not found, using default hyperparameters")

    # 设置日志模块
    os.makedirs("./logs", exist_ok=True)
    log_filename = f'./logs/{current_time}_{hyper.task_name}.log'
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    hyper.print_hyper()
    writer = SummaryWriter(log_dir=f'./logs/{hyper.task_name}')

    # 加载任务集
    dataset_path = hyper.task_folder_path
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Task folder not found: {dataset_path}")

    task_dir = os.path.join(dataset_path, "task")
    if not os.path.exists(task_dir):
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    tasks = os.listdir(task_dir)
    tasks.sort(key=_sortfunc)
    tasks = [os.path.join(dataset_path, "task", t) for t in tasks]

    if hyper.task_num != "all":
        tasks = tasks[:int(hyper.task_num)]
    logging.info(f"Loaded {len(tasks)} tasks for training from {dataset_path}")

    # 初始化多进程环境管理器
    se_mp = SubEnvMP(tasks, hyper)

    # 初始化Agent和模型
    model = create_model_with_pretrained(hyper.model, hyper)
    count = sum(p.numel() for p in model.parameters())
    logging.info(f"Total number of parameters: {count}")

    agent = Agent(model)
    agent.ac_model = model.to(agent.device)
    agent.set_hyperpara(hyper)
    agent.plot_attrs()

    # 加载模型权重（继续训练）
    weight_path = os.path.join("./weights", hyper.task_name)
    os.makedirs(weight_path, exist_ok=True)
    last_epo = -1
    if agent.load(os.path.join(weight_path, "last.pth"), hyper.device):
        last_epo = int(agent.epoch)
        logging.info(f'loaded weight in {os.path.join(weight_path, "last.pth")} with {last_epo} epoches')
    else:
        logging.info(f'create new weights in {os.path.join(weight_path, "last.pth")}')
    logging.info(f'Model:\n{agent.ac_model}')

    losses = None
    best = -1e99
    save_flag = False

    try:
        for epoch in range(last_epo+1, last_epo+hyper.num_epochs):
            logging.info(f"=== Epoch {epoch} ===")
            states = se_mp.reset()
            start_time = time.time()

            # 收集数据
            with torch.no_grad():
                for _ in tqdm(range(hyper.max_steps+1), desc=f"Epoch {epoch} Collect"):
                    batch_a_tensor, batch_p_tensor, batch_v_tensor, _ = agent.batch_desision(states)
                    batch_a = batch_a_tensor.squeeze(1).tolist()
                    batch_p = batch_p_tensor.squeeze(1).tolist()
                    batch_v = batch_v_tensor.squeeze(1).tolist()
                    states = se_mp.step(batch_a, batch_p, batch_v)

            # 收集回放缓冲区
            se_mp.replay_buffer_collect()
            logging.info(f"Collected {len(se_mp.replay_buffer)} datas in buffer, cost {time.time()-start_time:.3f} s")

            # 评估
            s, steps, rewards = se_mp.get_eval_msg()
            step = sum(steps) / len(steps) if steps else 0
            r = sum(rewards) / len(rewards) if rewards else 0
            finished_tasks = sum(1 for i in steps if i < hyper.max_steps)

            logging.info(f"[eval] of episode :{epoch}, task_finish : {finished_tasks} / {len(steps)}")
            logging.info(f"[eval] of episode :{epoch}, avg_score : {r}, avg_steps :{step}")

            # 训练
            if len(se_mp.replay_buffer) >= hyper.batch_size:
                losses = agent.learn(se_mp.replay_buffer)
                se_mp.replay_buffer.clear()

            # TensorBoard 记录
            writer.add_scalar('Reward/Succ.', finished_tasks/len(steps) if steps else 0, epoch)
            if losses is not None:
                writer.add_scalar('Loss/actor', losses[0], epoch)
                writer.add_scalar('Loss/critic', losses[1], epoch)
                writer.add_scalar('Loss/entropy', losses[2], epoch)
                writer.add_scalar('Loss/all', losses[3], epoch)
                logging.info("[loss] [%d] actor: %.2f, critic: %.2f, entropy: %.2f, all: %.2f",
                        epoch, losses[0], losses[1], losses[2], losses[3])

            fig = img_ploter(s, se_mp.tasks_process_order)
            writer.add_scalar('Reward/reward', r, epoch)
            writer.add_scalar('Reward/Spend Steps', step, epoch)
            writer.add_figure("Last_results", fig, global_step=epoch)
            plt.close(fig)

            # 保存检查点
            os.makedirs(weight_path, exist_ok=True)
            if save_flag:
                agent.save(epoch, os.path.join(weight_path, f"last_bak.pth"))
                save_flag = False
            else:
                save_flag = True
            agent.save(epoch, os.path.join(weight_path, "last.pth"))
            logging.info("[checkpoint] last.pth saved.")

            if r > best:
                best = r
                agent.save(epoch, os.path.join(weight_path, f"best.pth"))
                logging.info(
                    f"save best weight in {os.path.join(weight_path, f'best.pth')} with {epoch} epoches")

    except (TimeoutError, RuntimeError) as e:
        logging.error(f"Training error at epoch {epoch if 'epoch' in locals() else 'unknown'}: {e}")
        raise
    finally:
        # 确保清理子进程
        if 'se_mp' in locals():
            se_mp.cleanup()
        writer.close()


if __name__ == "__main__":
    import traceback
    try:
        main()
    except KeyboardInterrupt:
        logging.info("Training interrupted by user (Ctrl+C)")
        print("\n训练被用户中断")
    except Exception as e:
        logging.error(traceback.format_exc())
        raise
