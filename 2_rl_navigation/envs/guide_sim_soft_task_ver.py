#!/bin/python3
'''
全局静态约束：目标点不能生成在血管入口（介入点）的“物理后方”，这是绝对禁区。

局部动态自由：只要是在合法血管区域内，目标点生成在当前导丝尖端的**前方（进）或者后方（退）**都是允许的。这样 Agent 才能学会“回撤”操作来调整位置。
'''
#!/bin/python3
'''
这个是以没有造影的图像作为输入的任务。
'''

import numpy as np

import sys
sys.path.append("..") 
import json
import os
import math
import random
import pygame
import logging
import cv2
import io
import time
import pymunk
import heapq
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
from envs.metadata import GuideSimMetadata, HyperParams

logger = logging.getLogger(__name__)
current_time = time.strftime("%m-%d_%H-%M", time.localtime())

try:
    import simulation
    logger.info("Importing simulation from current directory")
except ImportError:
    try:
        from envs import simulation
        logger.info("Importing simulation from env directory")
    except ImportError as e:
        logger.error(
            "Failed to import simulation module.")
        raise e

SIZE = (512, 512)
def _angle_between_points(point1, point2):
    """计算两个点之间的角度"""
    x_diff = point2[0] - point1[0]
    y_diff = point2[1] - point1[1]
    return math.degrees(math.atan2(y_diff, x_diff))

G_RENDER_WIDTH  = 4
G_RENDER_RGB  = (43, 43, 43)
TARGET_RGB    = (255, 255, 255)
DEBUG_DRAW = False
SIMULATION_WIDTH = 512
SIMULATION_HIGHT = 512
MAX_NODES = 100
MIN_LENTH = 2

def rgb_to_gray(rgb:np.ndarray)->np.ndarray:
    return np.array(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))

def gray_to_rgb(gray:np.ndarray)->np.ndarray:
    if gray.shape[0] <= 3:
        gray = gray.swapaxes(0, 2)
        gray = gray.swapaxes(0, 1)
    return np.array(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))

def detect_self_collision(points, min_distance, ignore_adjacent=5):
    """
    检查给定点集是否发生自碰撞
    """
    N = len(points)
    points = np.array(points)
    for i in range(N):
        for j in range(i + ignore_adjacent + 1, N):
            dist = np.linalg.norm(points[i] - points[j])
            if dist < min_distance:
                return True
    return False

def l2_distance_square(point1, point2):
    """没有开根的欧氏距离 (为了优化计算速度)"""
    return (point1[0] - point2[0])**2 + (point1[1] - point2[1])**2

def l2_is_done(point1, point2, threshold):
    """判断两个点的欧氏距离是否在阈值范围内"""
    return l2_distance_square(point1, point2) <= threshold**2

def find_nearest_255(img_msk:np.ndarray, point):
    """
    找到离point最近的有效点
    img_msk: 二值图, 0为障碍, 255为通路
    """
    if img_msk[point[0], point[1]] == 255:
        return tuple(point)
    mask = (img_msk == 255)
    _, inds = distance_transform_edt(~mask, return_indices=True)
    return tuple(inds[:, point[0], point[1]])

def a_star(img_msk:np.ndarray, start, end):
    '''
    A*算法
    img_msk: 二值图, 0为障碍, 255为通路
    start: 起始点
    end: 终点
    return: 路径 (1为通路, 0为无效)
    '''
    start = find_nearest_255(img_msk, start)
    end = find_nearest_255(img_msk, end)
    h, w = img_msk.shape
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: abs(start[0]-end[0]) + abs(start[1]-end[1])}
    directions = [(-1,0),(1,0),(0,-1),(0,1)]
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == end:
            # 回溯路径
            path = np.zeros_like(img_msk, dtype=np.uint8)
            while current in came_from:
                path[current] = 1
                current = came_from[current]
            path[start] = 1
            path[end] = 1
            return path
        for d in directions:
            neighbor = (current[0]+d[0], current[1]+d[1])
            if 0<=neighbor[0]<h and 0<=neighbor[1]<w and img_msk[neighbor]==255:
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + abs(neighbor[0]-end[0]) + abs(neighbor[1]-end[1])
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
    # 无路径
    return np.zeros_like(img_msk, dtype=np.uint8)

class PointNormalLine:
    def __init__(self, p0, n1, n2):
        """
        p0: (x0, y0)  直线上一点
        n1, n2: (x1, y1), (x2, y2) 用两点定义法线方向
        """
        self.p0 = np.array(p0, dtype=np.float32)
        n1 = np.array(n1, dtype=np.float32)
        n2 = np.array(n2, dtype=np.float32)

        self.n = n2 - n1
        # self.n = self.perp(self.n)
        norm = np.linalg.norm(self.n)
        if norm < 1e-6:
            raise ValueError("法线方向两点不能重合")

        self.n /= norm  # 归一化，方便数值稳定
    
    def point_side(self, p, eps=2):
        """
        判断点 p 在直线哪一侧
        """
        p = np.array(p, dtype=np.float32)
        s = np.dot(self.n, p - self.p0)

        if s > eps:
            return True
        elif s < -eps:
            return False
        else:
            return False
    def perp(self, v):
        # 逆时针旋转90°
        return np.array([-v[1], v[0]], dtype=np.float32)

def a_star_distance(a_star_path:np.ndarray):
    """
    得到两个点之间的A*距离
    """
    if len(a_star_path.shape) > 2:
        raise ValueError(f"a_star_path should be a 2D array, got {a_star_path.shape}")
    
    return int(np.sum(a_star_path))

def surf_to_ndarray(surf:pygame.Surface, alpha=False):
    """pygame image to cv2 form image"""
    if surf.get_bitsize() == 8:
        frame_np = np.array(pygame.surfarray.pixels2d(surf))
    else:
        frame_np = np.array(pygame.surfarray.pixels3d(surf))
    
    if alpha:
        alpha_np = np.array(pygame.surfarray.pixels_alpha(surf))[:,:,np.newaxis]
        frame_np = np.append(frame_np, alpha_np, axis=2)
    
    if surf.get_bitsize() == 24:
        frame_np = np.transpose(frame_np, (1, 0, 2))
    else:
        frame_np = np.transpose(frame_np, (1, 0, 2))
    return frame_np


def ndarray_to_surf(ndarray:np.ndarray):
    conv_img = pygame.surfarray.make_surface(ndarray[:,:,:3])
    conv_img = pygame.transform.rotate(conv_img, 90)
    return pygame.transform.flip(conv_img,False,True)

def ndarray_gray_to_surf(ndarray:np.ndarray):
    ndarray = gray_to_rgb(ndarray)
    if ndarray.shape[0] <= 3:
        ndarray = ndarray.swapaxes(0, 2)
    conv_img = pygame.surfarray.make_surface(ndarray[:,:,:3])
    conv_img = pygame.transform.rotate(conv_img, 90)
    return pygame.transform.flip(conv_img,False,True)

def surf_gray_to_ndarray(surf:pygame.Surface):
    if surf.get_bitsize() == 8:
        frame_np = np.array(pygame.surfarray.pixels2d(surf))
    else:
        frame_np = np.array(pygame.surfarray.pixels3d(surf))
        frame_np = rgb_to_gray(frame_np)
    return frame_np

class GuidewireEnv():
    def __init__(self, task_path:str=None, dataset_path: str = None, hyper_params:HyperParams = None):
        if dataset_path is None:
            self.dataset_path = os.path.dirname(os.path.dirname(task_path))
        else:
            self.dataset_path = dataset_path
        self.metadata = GuideSimMetadata()
        if hyper_params is not None:
            self.hyper_params = hyper_params
        else:
            self.hyper_params = HyperParams()
        self.engine = simulation.GuideWireEngine()
        self.bg_surf = None
        self.mask_surf = None
        self.task_path = task_path
        self.reff_surf = None
        self._angle = None
        self._mask_surf_np = None
        self.a_star_path_np = None
        self.valid_spawn_mask = None # 新增：合法采样掩码
        self.load_task(task_path)
        
        self.step_punishment = 0.00
        self.image_size:tuple[int, int] = self.hyper_params.img_size

        self.now_step = 0
        self.g_surface:pygame.Surface = pygame.Surface(SIZE, pygame.SRCALPHA)
        self.display:pygame.Surface = pygame.Surface(SIZE)

        self._goal_rect_color = (255, 255, 255)
        self._goal_rect_width = 40
        self._goal_line_width = 4
        self.iniallized = False
        self._now_json = None
        self.draw_options = None
        self.gray = True

        self.last_a_star = None
        self.inial_a_star = None
        # self.hyper_params.use_soft_task = False
        
        self.line = None 
        self.soft_task_force_reset_higher_limit = 15
        self.soft_task_force_reset_lower_limit = 8
        self.soft_task_force_reset_limit = random.randint(
            self.soft_task_force_reset_lower_limit, self.soft_task_force_reset_higher_limit)
        self.soft_task_force_reset_cnt = 0

    def load_task(self, task_path:str, file_reload=True):
        """加载任务"""
        self.engine.clear_all()
        
        if file_reload:
            self.metadata.load_from_json(task_path)
            # Win和Linux的兼容性考虑
            self.metadata.background_path = \
                self.metadata.background_path.replace("\\", "/")
            self.metadata.mask_path = \
                self.metadata.mask_path.replace("\\", "/")
            self.metadata.no_angiography = \
                self.metadata.no_angiography.replace("\\", "/")
            if self.hyper_params.use_no_angiography:
                self.bg_surf = pygame.image.load(
                            os.path.join(self.dataset_path, self.metadata.no_angiography))
                self.reff_surf = pygame.image.load(
                        os.path.join(self.dataset_path, self.metadata.background_path))
            else:
                self.bg_surf = pygame.image.load(
                            os.path.join(self.dataset_path, self.metadata.background_path))
            self.mask_surf = pygame.image.load(
                        os.path.join(self.dataset_path, self.metadata.mask_path))

            self._mask_surf_np = rgb_to_gray(surf_to_ndarray(self.mask_surf))
            self.bg_surf   = pygame.transform.scale(self.bg_surf, SIZE)
            self.mask_surf = pygame.transform.scale(self.mask_surf, SIZE)

        self.engine.draw_walls_by_mask(self.mask_surf, friction=0.1)
        if self.metadata.guide_pos_lst is None:
            self.create_base_guide()
        else:
            self._angle = _angle_between_points(self.metadata.insert_pos, 
                                          self.metadata.direct_pos)
            self.engine.set_guide_by_list(self.metadata.guide_pos_lst,
                                          self.metadata.radius,
                                          self._angle)

        while len(self.engine.balls) < MIN_LENTH:
            self.engine.insert_a_ball(radius=self.metadata.radius,
                                     direct_angle=self._angle)
        
        # 为了兼容性保留 Line 对象，但在 soft_task 采样中不再使用
        self.line = PointNormalLine(self.metadata.insert_pos[::-1], 
                                    self.metadata.insert_pos[::-1], 
                                    self.metadata.direct_pos[::-1])
        
        # === 新增：生成测地线掩码 ===
        self._generate_valid_spawn_mask()
        
        self.iniallized = True

    def _generate_valid_spawn_mask(self):
        """
        基于测地线距离(Geodesic Distance)生成合法采样掩码。
        使用物理阻断+泛洪算法，解决U型弯和身后采样问题。
        """
        mask = self._mask_surf_np.copy()
        h, w = mask.shape
        
        # 准备几何数据 (x, y)
        start_pos = np.array(self.metadata.insert_pos, dtype=float)
        direct_pos = np.array(self.metadata.direct_pos, dtype=float)
        radius = self.metadata.radius
        
        vec = direct_pos - start_pos
        vec_norm = np.linalg.norm(vec)
        if vec_norm > 0:
            vec /= vec_norm
        ortho_vec = np.array([-vec[1], vec[0]])

        # 1. 建立单向阀 (阻断线) - 位于起点位置
        valve_center = start_pos - vec * (radius * 0.5)
        p1 = valve_center + ortho_vec * (radius * 4)
        p2 = valve_center - ortho_vec * (radius * 4)
        
        block_mask = np.zeros_like(mask, dtype=np.uint8)
        # cv2.line 使用 (x, y) 坐标
        cv2.line(block_mask, tuple(p1.astype(int)), tuple(p2.astype(int)), 255, 3)
        
        flood_mask = mask.copy()
        flood_mask[block_mask == 255] = 0 

        # 2. 寻找种子点 (Seed) - 使用正确的 numpy [y, x] 索引
        seed_node = None
        for r_factor in range(2, 12):
            test_point = start_pos + vec * (radius * r_factor)
            tx, ty = int(test_point[0]), int(test_point[1])
            
            if 0 <= ty < h and 0 <= tx < w:
                if flood_mask[ty, tx] == 255:
                    seed_node = (tx, ty)
                    break
        
        # 容错机制：如果找不到合法种子，回退到原始掩码
        if seed_node is None:
            # logger.warning("Failed to find geodesic seed, using fallback mask.")
            self.valid_spawn_mask = mask.copy()
            return

        # 3. 泛洪计算 (BFS)
        dist_map = np.full((h, w), -1, dtype=np.int32)
        sx, sy = seed_node
        
        queue = [(0, seed_node)]
        dist_map[sy, sx] = 0 # [y, x]
        
        directions = [(-1,0), (1,0), (0,-1), (0,1)]
        
        idx = 0
        while idx < len(queue):
            d, (cx, cy) = queue[idx]
            idx += 1
            
            new_d = d + 1
            for dx, dy in directions:
                nx, ny = cx + dx, cy + dy
                # 边界检查 (ny是行, nx是列)
                if 0 <= ny < h and 0 <= nx < w:
                    if flood_mask[ny, nx] == 255 and dist_map[ny, nx] == -1:
                        dist_map[ny, nx] = new_d
                        queue.append((new_d, (nx, ny)))
        
        # 4. 生成最终掩码 (过滤掉离起点太近的点)
        # 约 6-8 个节点长度，确保导丝有空间伸展
        min_safe_dist = radius * 12 
        self.valid_spawn_mask = np.zeros_like(mask)
        self.valid_spawn_mask[dist_map > min_safe_dist] = 255

    def create_base_guide(self):
        """创建基础导丝"""
        if self.metadata.insert_pos is not None and \
              self.metadata.direct_pos is not None and \
              self.metadata.target_pos is not None:
            self._angle = _angle_between_points(self.metadata.insert_pos, 
                                          self.metadata.direct_pos)
            self.engine.create_ini_guidewire(
                self.metadata.radius,
                self.metadata.insert_pos,
                ini_len= 3,
                direct_angle=self._angle
            )

    def step(self, action:int)->tuple[np.ndarray, float, bool, dict]:
        self.now_step += 1
        exact = 1000
        action = int(action)
        # 输入动作
        if action == 0:
            if len(self.engine.balls) <= MAX_NODES:
                self.engine.insert_a_ball(radius=self.metadata.radius,
                                           direct_angle=self._angle)
        elif action == 1:
            if len(self.engine.balls) > MIN_LENTH:
                self.engine.pull_back_a_ball(direct_angle=self._angle)
        elif action == 2:
            self.engine.bend_guidewire(d_angle=10)
        elif action == 3:
            self.engine.bend_guidewire(d_angle=-10)
        elif action == 4:
            pass
        else:
            raise Exception("action error")

        # 物理引擎进行计算
        for _ in range(exact):
            self.engine.space.step(1 / exact)

        # 导丝以及终点的位置坐标
        pos_g_tip = self.get_now_tip_pos()
        pos_target = self.get_now_target_pos()
        done = False
        now_dis = self.get_a_star_distance()  # self.a_star_path_np也会被更新
        is_collision = detect_self_collision(self.engine.get_guide_pos_list(),
                                              2.5*self.metadata.radius,
                                              )
        if l2_is_done(pos_g_tip, pos_target, 4.5 * self.metadata.radius):
            done = True
            now_dis = 4 * self.metadata.radius
            # reward = -math.log( l2_distance_square(pos_g_tip, pos_target) ** 0.5 * 0.001)
            # 成功到达终点之后的稀疏奖励
            # reward = -math.log( ( 4 * self.metadata.radius / self.inial_a_star)  * 0.05 + 0.0001)
            # reward = math.log(self.inial_a_star / ( now_dis**2 / self.inial_a_star + 1e-5) )
            reward = 5
        else:
            d_penalty = 0
            if is_collision and action!=1: # 惩罚缠绕但是不执行导丝撤回的情况
                d_penalty = 4.0 * self.metadata.radius  # 相当于因缠绕损失了有效推进
            if len(self.engine.balls) <= 2 and action==1:
                d_penalty = 4.0 * self.metadata.radius  # 惩罚过度撤回导致导丝节点过少的情况
            reward_dis = now_dis + d_penalty
            # 没有到达终点，但是已经超出了最大步数限制
            if self.now_step >= self.hyper_params.max_steps:
                done = True
                # 没有到达终点的最终稀疏奖励，使用最终距离
                reward = math.log(self.inial_a_star / ( (reward_dis)**2 / self.inial_a_star + 1e-5) )
            else:
                # 使用A*距离的差值作为密集奖励
                reward = (self.last_a_star - reward_dis) / 45
                reward = reward * 1.25 if reward < 0. else reward   # 远离终点时，会有额外的惩罚

        self.last_a_star = now_dis
        
        s = self.render()
        # s = np.array(s, dtype=np.float32) / 255.

        return s, reward, done, (pos_g_tip, pos_target, self.now_step, is_collision)

    def get_a_star_path(self)->np.ndarray:
        a_star_path_np = a_star(self._mask_surf_np,
                                self.engine.get_guide_tip_pos(),
                                self.metadata.target_pos)
        return a_star_path_np

    def get_a_star_distance(self):
        pos_g_tip = self.get_now_tip_pos()
        pos_target = self.get_now_target_pos()
        self.a_star_path_np = a_star(self._mask_surf_np,
                            pos_g_tip,
                            pos_target)
        return a_star_distance(self.a_star_path_np)

    def render(self, _return_array=True)->np.ndarray:
        # 绘制导丝
        self.g_surface.fill((255,255,255, 0))
        self._draw_guidewire(self.g_surface)
        # 对导丝进行高斯模糊
        blured_arr = cv2.GaussianBlur(surf_to_ndarray(self.g_surface, True), (5, 5), 0)
        img_encode_bytes = cv2.imencode(".png", blured_arr)[1].tobytes()
        picture_stream  = io.BytesIO(img_encode_bytes)
        surf_blured = pygame.image.load(picture_stream, ".png")

        # 输出背景
        self.display.blit(self.bg_surf, (0,0))
        if DEBUG_DRAW:        
            self.engine.space.debug_draw(self.draw_options)  # 绘制新图案
        self.display.blit(surf_blured, (0,0))

        target_pos2D = self.metadata.target_pos
        w, h = self._goal_rect_width, self._goal_rect_width
        rect = (target_pos2D[0] - w/2, target_pos2D[1] - h/2, w, h)
        pygame.draw.rect(self.display, TARGET_RGB, rect, self._goal_line_width)

        # 然后, 图片变成多通道的，把参考图压在通道里
        if self.hyper_params.use_no_angiography:
            # 图像需要缩放的情况
            if self.display.get_size() != self.hyper_params.img_size\
                and self.hyper_params.img_size is not None:
                out = pygame.transform.scale(self.display, self.hyper_params.img_size)
                out_reff = pygame.transform.scale(self.reff_surf, self.hyper_params.img_size)
            
            out = surf_to_ndarray(out)
            out_reff = surf_gray_to_ndarray(out_reff)
            
            # 灰度处理
            if self.gray:
                out = np.expand_dims(rgb_to_gray(out), axis=0)
                out_reff = np.expand_dims(out_reff, axis=0)
                # out = np.transpose(out, (0,2,1))
                out_reff = np.transpose(out_reff, (0,2,1))
                    
                
                out = np.concatenate([out, out_reff], axis=0)
                return out
        else:
            # 图像需要缩放的情况
            if self.display.get_size() != self.hyper_params.img_size\
                and self.hyper_params.img_size is not None:
                out = pygame.transform.scale(self.display, self.hyper_params.img_size)
            out = surf_to_ndarray(out)
            if self.gray:
                out = np.expand_dims(rgb_to_gray(out), axis=0)
                return out

    def get_now_info(self) -> str:
        return f"Metadata:\n{self.metadata}\nHyperParams:\n{self.hyper_params}"
    
    def reset(self)->np.ndarray:
        if not self.hyper_params.use_soft_task:
            del self.engine
            self.engine = simulation.GuideWireEngine()
            self.load_task(self.task_path, False)
            self.now_step = 0
            self.last_a_star = self.get_a_star_distance()
            self.inial_a_star = self.last_a_star
            return self.render()
        else:
            return self.reset_soft_task()

    def sample_goal_debug(self, dist):
        """
        [Debug Mode] 强制全量采样并记录历史，用于可视化验证。
        """
        max_sample_times = 2000 # 强制跑满以便观察分布
        rejection_min_dist = max(8*self.metadata.radius, dist*0.50)
        h, w = self._mask_surf_np.shape
        
        # === DEBUG: 初始化记录 ===
        # 记录格式: (x, y, status) 方便 cv2 画图
        self.debug_sample_history = [] 
        valid_candidates = []

        # 1. 获取尖端坐标 [x, y]
        pos_tip = self.get_now_tip_pos()[::-1]
        tip_x = pos_tip[0] 
        tip_y = pos_tip[1]
        tip_xy = (tip_x, tip_y)

        for i in range(max_sample_times):
            rand_x = np.random.normal(0, dist)
            rand_y = np.random.normal(0, dist)
            
            sample_x = tip_x + (1 - rand_x)
            sample_y = tip_y + (1 - rand_y)
            pos_xy = (sample_x, sample_y)
            
            # 记录用于 Debug 的点 (x, y)
            debug_pt = (sample_x, sample_y)

            # 3. 距离检查
            sampled_dist = l2_distance_square(pos_xy, tip_xy)
            if sampled_dist < rejection_min_dist**2 or sampled_dist > dist**2:
                self.debug_sample_history.append((*debug_pt, "DIST"))
                continue
            
            # 4. 越界检查
            ix = int(sample_x) # Col
            iy = int(sample_y) # Row
            if iy < 0 or iy >= h or ix < 0 or ix >= w:
                self.debug_sample_history.append((*debug_pt, "OOB"))
                continue
            
            # 5. Mask 检查
            is_valid = False
            if self.valid_spawn_mask is None:
                if self._mask_surf_np[iy, ix] == 255:
                     if len(self.engine.balls) < 6:
                        if not self.line.point_side(pos_xy):
                             self.debug_sample_history.append((*debug_pt, "LINE"))
                             continue
                     is_valid = True
            else:
                # 【关键修正】这里必须是 [iy, ix]，千万不能反
                if self.valid_spawn_mask[iy, ix] == 255:
                    is_valid = True
            
            # 6. 记录结果
            if is_valid:
                self.debug_sample_history.append((*debug_pt, "OK"))
                # 返回 (y, x) 给环境逻辑使用
                valid_candidates.append((sample_y, sample_x))
            else:
                self.debug_sample_history.append((*debug_pt, "MASK"))

        # 返回第一个合法的，保证程序能跑
        if valid_candidates:
            return valid_candidates[0]
        else:
            return None

    # def sample_goal(self, dist):
    #     """
    #     [Normal Mode] 高效采样版本。
    #     """
    #     max_sample_times = 2000
    #     rejection_min_dist = max(8*self.metadata.radius, dist*0.50)
    #     h, w = self._mask_surf_np.shape # h=Row(Y), w=Col(X)

    #     # 1. 获取尖端坐标 [x, y]
    #     pos_tip = self.get_now_tip_pos()[::-1]
    #     tip_x, tip_y = pos_tip[0], pos_tip[1]
    #     tip_xy = (tip_x, tip_y)

    #     for i in range(max_sample_times):
    #         rand_x = np.random.normal(0, dist)
    #         rand_y = np.random.normal(0, dist)
            
    #         # 2. 生成采样点
    #         sample_x = tip_x + (1 - rand_x)
    #         sample_y = tip_y + (1 - rand_y)
            
    #         # 3. 距离检查
    #         pos_xy = (sample_x, sample_y)
    #         sampled_dist = l2_distance_square(pos_xy, tip_xy)
    #         if sampled_dist < rejection_min_dist**2 or sampled_dist > dist**2:
    #             continue

    #         # 4. 越界检查
    #         ix = int(sample_x) # Col
    #         iy = int(sample_y) # Row
    #         if iy < 0 or iy >= h or ix < 0 or ix >= w:
    #             continue

    #         # 5. Mask 检查 [Row, Col] -> [iy, ix]
    #         if self.valid_spawn_mask is None:
    #             # 兼容性回退
    #             if self._mask_surf_np[iy, ix] == 255:
    #                  if len(self.engine.balls) < 6:
    #                     if not self.line.point_side(pos_xy):
    #                         continue
    #                  return (sample_x, sample_y) # 返回 (y, x) 适配 set_now_target_pos
    #         else:
    #             # 【关键修正】必须是 [iy, ix]
    #             if self.valid_spawn_mask[iy, ix] == 255:
    #                 return (sample_x, sample_y) # 返回 (y, x)

    #     return None
    
    def sample_goal(self, dist):
        """
        以当前导丝的尖端坐标为圆心，dist为半径，随机生成一个点，作为新的目标点.
        这个点必须位于MASK中的合法位置，否则重新采样，直到采样到合法的点。
        """
        # 最大采样次数，都失败的话就放弃采样
        max_sample_times = 200
        # 小于这个距离的点会被拒绝
        rejection_min_dist = max(8*self.metadata.radius, dist*0.70)
        entry = np.array(self.metadata.insert_pos, dtype=np.float32)
        # print(f"rejection_min_dist: {rejection_min_dist}")
        theta = self._angle * np.pi / 180.0
        forward = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        h, w = self._mask_surf_np.shape

        for i in range(max_sample_times):
            pos = self.get_now_tip_pos()
            # 逆高斯采样，即边缘的概率更高
            pos = (pos[0] + (1-np.random.normal(0, dist)), pos[1] + (1-np.random.normal(0, dist)))
            sampled_dist = l2_distance_square(pos, self.get_now_tip_pos())
            # 如果采样到的坐标离圆心太近，则拒绝采样
            if sampled_dist < rejection_min_dist**2:
                continue
            # 如果采样到的坐标在圆外，则依旧拒绝采样
            if sampled_dist > dist**2:
                continue
            # 越界直接拒绝
            x, y = int(pos[0]), int(pos[1])
            if x < 0 or x >= w or y < 0 or y >= h:
                continue
            # 拒绝插入点背面区域
            # if self.line.point_side(pos):
            #     continue
            if len(self.engine.balls) < 6:
                if not self.line.point_side(pos):
                    # print(f"拒绝采样到背后的点 {pos}")
                    continue
            if self._mask_surf_np[int(pos[0]), int(pos[1])] == 255:
                # print(f"Sample goal: {l2_distance_square(pos, self.get_now_tip_pos()) ** 0.5}")
                return pos[::-1]
        else:
            return None

    def reset_soft_task(self, debug=False) -> np.ndarray:
        if self.iniallized:
            is_collision = detect_self_collision(self.engine.get_guide_pos_list(),
                                                4.5*self.metadata.radius,
                                                )
            resampled_target = self.sample_goal(self.hyper_params.soft_task_dist)
        else:
            if debug:
                print(f"not iniallized")
            is_collision = False
            resampled_target = None
        if not is_collision and \
            resampled_target is not None and \
            self.soft_task_force_reset_cnt < self.soft_task_force_reset_limit:
            
            if debug:
                print(f"is_collision {is_collision} resampled_target {resampled_target}")
            self.set_now_target_pos(resampled_target)
            self.soft_task_force_reset_cnt += 1
        else:
            self.soft_task_force_reset_cnt = 0
            self.soft_task_force_reset_limit = random.randint(
                self.soft_task_force_reset_lower_limit, self.soft_task_force_reset_higher_limit)
            del self.engine
            self.engine = simulation.GuideWireEngine()
            self.load_task(self.task_path, False)

            resampled_target = self.sample_goal(self.hyper_params.soft_task_dist)
            if resampled_target is not None:
                self.set_now_target_pos(resampled_target)
            if debug:
                print(f"reset all")
        self.now_step = 0
        self.last_a_star = self.get_a_star_distance()
        self.inial_a_star = self.last_a_star
        return self.render()

    def close(self)->None:
        ...

    def _draw_guidewire(self, surface:pygame.Surface, color=None, width=None,):
        """ 绘制导丝 """
        g_color = G_RENDER_RGB if color is None else color
        g_width = G_RENDER_WIDTH if width is None else width

        points = []
        # 获取导丝的位姿信息并绘制导丝
        for i in self.engine.balls:
            points.append(i.body.position.int_tuple)
        if len(points) > 1:
            pygame.draw.lines(surface, g_color, False, points, g_width)
            pygame.draw.circle(surface, g_color, points[-1], g_width//2)

    def get_now_tip_pos(self) -> list:
        """获取导丝尖部坐标"""
        # 防止出界
        pos = self.engine.get_guide_tip_pos()
        pos[0] = SIMULATION_HIGHT-1 if pos[0] > SIMULATION_HIGHT else pos[0]
        pos[0] = 0 if pos[0] < 0 else pos[0]
        pos[1] = SIMULATION_WIDTH-1 if pos[1] > SIMULATION_WIDTH else pos[1]
        pos[1] = 0 if pos[1] < 0 else pos[1]
        return pos
    
    def get_now_target_pos(self) -> list:
        """获取目标点坐标"""
        return self.metadata.target_pos[::-1]

    def set_now_target_pos(self, pos_like) -> list:
        """获取目标点坐标"""
        pos_like = list(map(int, pos_like))
        self.metadata.target_pos = pos_like
    
    def set_soft_task_threashold(self, dist:float) -> None:
        """设置软任务生成距离"""
        self.hyper_params.soft_task_dist = dist


if __name__ == "__main__":
    eval_env = GuidewireEnv()