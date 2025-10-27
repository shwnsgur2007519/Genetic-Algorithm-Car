import pygame
import math
import random
import sys
import os
import json
import cv2
import numpy as np


pygame.init()

# 기본 설정
WIDTH, HEIGHT = 1000, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI 레이싱 - 자동 저장/불러오기 + 진행도 표시")

clock = pygame.time.Clock()

# 색상
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)

# 폰트 (차량 내부 진행도 표시용)
FONT_SMALL = pygame.font.SysFont(None, 18)


# ----------------------------------------
# 중심 경로 추출 & 유틸
# ----------------------------------------

def order_polyline_nearest(points):
    """가까운 점부터 순서화(대략적인 루프 정렬). points: (x,y) list"""
    if not points:
        return []
    pts = points.copy()
    used = np.zeros(len(pts), dtype=bool)
    ordered = []
    idx = 0
    ordered.append(pts[idx])
    used[idx] = True
    
    max_distance = 50  # 최대 허용 거리 (픽셀)
    
    for _ in range(1, len(pts)):
        last = ordered[-1]
        # 남은 점들 중 최단거리 선택
        diffs = np.array(pts) - np.array(last)
        d2 = np.sum(diffs**2, axis=1)
        d2[used] = 1e18  # 이미 사용된 점은 제외
        
        # 거리가 max_distance보다 큰 점들도 제외
        distances = np.sqrt(d2)
        too_far = distances > max_distance
        d2[too_far] = 1e18
        
        idx = int(np.argmin(d2))
        if d2[idx] >= 1e18:  # 더 이상 적절한 점이 없으면 중단
            break
            
        ordered.append(pts[idx])
        used[idx] = True
    return ordered


def resample_polyline(points, spacing=10.0, closed=True):
    """폴리라인을 호길이 균일 간격으로 리샘플"""
    if len(points) < 2:
        return points
    pts = np.array(points, dtype=np.float32)
    if closed:
        pts = np.vstack([pts, pts[0]])
    segs = pts[1:] - pts[:-1]
    seglens = np.sqrt((segs**2).sum(axis=1))
    total = float(seglens.sum())
    if total == 0:
        return [tuple(map(int, p)) for p in pts[:-1]]
    num = max(3, int(total / spacing))
    target_s = np.linspace(0, total, num=num, endpoint=False)
    # 누적 길이
    cum = np.hstack([[0.0], np.cumsum(seglens)])
    res = []
    j = 0
    for s in target_s:
        while j < len(seglens) - 1 and cum[j+1] < s:
            j += 1
        seg_s = s - cum[j]
        t = 0.0 if seglens[j] == 0 else seg_s / seglens[j]
        p = pts[j] + t * segs[j]
        res.append((float(p[0]), float(p[1])))
    return res

def advance_monotonic(prev_s, s, total):
    """이전 s에서 앞으로 가장 가까운 방향으로 진행(모듈로 total)"""
    delta = (s - prev_s) % total
    return (prev_s + delta) % total

def extract_track_path(track_path):
    """빨간색 중앙선을 따라 트랙 경로를 추출"""
    img = cv2.imread(track_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # (1) 빨간색 범위 마스크 (중앙선)
    lower_red1 = np.array([0, 120, 120])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 120])
    upper_red2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # (2) 파랑(시작점)과 초록(끝점) 찾기
    lower_blue, upper_blue = np.array([100, 100, 100]), np.array([140, 255, 255])
    lower_green, upper_green = np.array([40, 100, 100]), np.array([80, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    start_pts = cv2.findNonZero(mask_blue)
    end_pts = cv2.findNonZero(mask_green)
    try:
        start = tuple(start_pts[0][0])
        end = tuple(end_pts[0][0])
    except:
        raise ValueError("시작/끝 지점을 찾을 수 없습니다.")

    # (3) 빨간 선의 좌표 추출
    try:
        pts = cv2.findNonZero(mask)
        pts = [(int(p[0][0]), int(p[0][1])) for p in pts]
    except:
        raise ValueError("빨간 중심선을 찾을 수 없습니다.")

    # (4) 경로 정렬: 시작점에서 가까운 점부터 가까운 순으로 정렬
    ordered = sorted(pts, key=lambda p: (p[0]-start[0])**2 + (p[1]-start[1])**2)
    ordered = order_polyline_nearest(ordered)  # 가까운 점부터 순서대로 연결

    # (5) 등간격 리샘플링 (균일 간격)
    path_points = resample_polyline(ordered, spacing=50.0, closed=False)

    print(f"✅ 중심선 기반 경로 {len(path_points)}개 생성")
    return path_points, start, end

# ----------------------------------------
# 트랙 불러오기
# ----------------------------------------
TRACK_SIZE = 3000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_NAME = "shortcut_track1_80mm.png"
TRACK_PATH = os.path.join(BASE_DIR, FILE_NAME)
BEST_GENE_PATH = os.path.join(BASE_DIR, "best_gene.json")

TRACK_PATH = os.path.join(BASE_DIR, FILE_NAME)


# 원본 트랙 로드 (크기 확보)
track_orig = pygame.image.load(TRACK_PATH).convert()
orig_w, orig_h = track_orig.get_size()

# ✅ 원본 좌표계에서 중심 경로 추출 (raw)
track_path_points_raw, start_coord_raw, end_coord_raw = extract_track_path(TRACK_PATH)

# 표시용 트랙 사이즈 — 기존 코드와 호환 위해 정사각형 3000 유지
disp_w, disp_h = TRACK_SIZE, TRACK_SIZE
scale_x = disp_w / orig_w
scale_y = disp_h / orig_h

# 트랙 이미지 스케일
track = pygame.transform.scale(track_orig, (disp_w, disp_h))

# ⬇ 진행도/표시용으로 사용할 스케일된 경로 포인트
track_path_points = [(int(px * scale_x), int(py * scale_y)) for (px, py) in track_path_points_raw]
start_coord = start_coord_raw[0] * scale_x, start_coord_raw[1] * scale_y
end_coord = end_coord_raw[0] * scale_x, end_coord_raw[1] * scale_y





ROAD_COLOR = WHITE
OFFROAD_COLOR = BLACK


# ----------------------------------------
# 전역 센서 설정
# ----------------------------------------
SENSOR_ANGLES = [-50, -30, -10, 10, 30, 50, 70, -70]  # 감지 각도 리스트
MAX_SENSOR_DISTANCE = 600  # 센서 감지 거리

# ----------------------------------------
# 진행도 계산 함수
# ----------------------------------------


def get_progress(car_pos, path_points):
    """차량 위치를 기준으로 트랙 진행도(0.0~1.0)를 계산"""
    if not path_points:
        return 0.0
    closest_index = None
    min_dist = float("inf")
    for i, (px, py) in enumerate(path_points):
        dist = math.hypot(px - car_pos[0], py - car_pos[1])
        if dist < min_dist:
            min_dist = dist
            closest_index = i
    progress_ratio = closest_index / len(path_points)
    return progress_ratio

# ----------------------------------------
# 🚗 Car 클래스
# ----------------------------------------
class Car:
    def __init__(self, x, y):
        self.original_image = pygame.Surface((60, 30), pygame.SRCALPHA)
        pygame.draw.polygon(self.original_image, BLUE, [(0, 0), (60, 15), (0, 30)])
        self.image = self.original_image
        self.rect = self.image.get_rect(center=(x, y))
        self.angle = 0
        self.speed = 3.0
        self.max_speed = 12
        self.acceleration = 0.2
        self.turn_speed = 18
        self.friction = 0.98
        self.alive = True
        self.distance_traveled = 0

    def update(self, turn_input, track_surface):
        if not self.alive:
            return

        # 전진 유지
        self.speed += self.acceleration
        self.speed *= self.friction
        self.speed = min(self.speed, self.max_speed)

        if abs(self.speed) > 0.1:
            self.angle -= self.turn_speed * turn_input * (self.speed / self.max_speed)

        rad = math.radians(self.angle)
        self.rect.x += math.cos(rad) * self.speed
        self.rect.y += math.sin(rad) * self.speed
        self.distance_traveled += abs(self.speed)

        self.check_offroad(track_surface)

    def check_offroad(self, track_surface):
        x, y = int(self.rect.centerx), int(self.rect.centery)
        if 0 <= x < track_surface.get_width() and 0 <= y < track_surface.get_height():
            color = track_surface.get_at((x, y))[:3]
            if color == OFFROAD_COLOR:
                self.alive = False
        else:
            self.alive = False

    def sense(self, track_surface, max_distance=MAX_SENSOR_DISTANCE):
        """센서로 검정색(트랙 끝) 감지"""
        distances = []
        for a in SENSOR_ANGLES:
            total_angle = self.angle + a
            rad = math.radians(total_angle)
            distance = 0
            while distance < max_distance:
                x = int(self.rect.centerx + math.cos(rad) * distance)
                y = int(self.rect.centery + math.sin(rad) * distance)
                if x < 0 or x >= track_surface.get_width() or y < 0 or y >= track_surface.get_height():
                    break
                color = track_surface.get_at((x, y))[:3]
                if color == OFFROAD_COLOR:
                    break
                distance += 5
            distances.append(distance)
        return distances

    def draw(self, surface, camera_offset, label_text=None):
        if not self.alive:
            return
        rotated_image = pygame.transform.rotate(self.original_image, -self.angle)
        new_rect = rotated_image.get_rect(center=self.rect.center)
        surface.blit(rotated_image,
                     (new_rect.x - camera_offset[0], new_rect.y - camera_offset[1]))

        # 차량 내부에 진행도(%) 표시
        if label_text is not None:
            text_surf = FONT_SMALL.render(label_text, True, WHITE)
            text_rect = text_surf.get_rect(center=(self.rect.centerx - camera_offset[0],
                                                   self.rect.centery - camera_offset[1]))
            # 가독성을 위한 얇은 테두리(드랍쉐도우) 표현
            shadow = FONT_SMALL.render(label_text, True, BLACK)
            shadow_rect = shadow.get_rect(center=(text_rect.centerx + 1, text_rect.centery + 1))
            surface.blit(shadow, shadow_rect)
            surface.blit(text_surf, text_rect)


# ----------------------------------------
# 🧠 CarAI 클래스
# ----------------------------------------
class CarAI:
    def __init__(self, x, y, gene=None):
        self.car = Car(x, y)
        self.num_sensors = len(SENSOR_ANGLES)
        self.progress = 0.0  # 0..1 진행도
        self.bonus_score = 0.0
        self.goal_reached = False

        if gene:
            # 기존 JSON에서 키-값 dict로 불러온 경우
            if isinstance(gene, dict):
                self.gene = [gene[str(a)] for a in SENSOR_ANGLES] + [gene.get("bias", 0.0)]
            else:
                self.gene = gene
        else:
            # 새 유전자 초기화 (센서 수 + bias)
            self.gene = [random.uniform(-1, 1) for _ in range(self.num_sensors + 1)]

    def think(self, sensors):
        w_turn = self.gene[:self.num_sensors]
        b_turn = self.gene[self.num_sensors]
        turn = sum(w * s for w, s in zip(w_turn, sensors)) + b_turn
        turn = math.tanh(turn / 3000.0)
        return turn

    def update(self, track_surface, frame_count):
        if not self.car.alive:
            return
        sensors = self.car.sense(track_surface)
        turn = self.think(sensors)
        self.car.update(turn, track_surface)
        
        
        self.progress = get_progress(self.car.rect.center, track_path_points)

        if self.reached_goal(end_coord) and self.car.alive:
            self.goal_reached = True
            self.progress = 1.0
            bonus = 1000000 - (frame_count * 1000 / 60)
            self.bonus_score += max(bonus, 0)
            self.car.alive = False
            print(f"도착~ ({frame_count})")


    def fitness(self, path_points):
        progress = get_progress(self.car.rect.center, path_points)
        # 진행도 기반 + 이동 거리 보정
        score = progress * 10000 + self.bonus_score
        return score
    
    def reached_goal(self, goal_pos, threshold=200):
        """목표점 근처 도달 여부 확인"""
        x, y = self.car.rect.center
        gx, gy = goal_pos
        return math.hypot(x - gx, y - gy) < threshold



# ----------------------------------------
# 🧩 EvolutionTrainer 클래스
# ----------------------------------------
class EvolutionTrainer:
    def __init__(self, population_size=20):
        self.population_size = population_size
        self.generation = 1
        self.agents = []
        self.load_best()  # 실행 시 저장된 최고 유전자 불러오기

    # ----------------------------------------
    # 📂 이전 세대 불러오기
    # ----------------------------------------
    def load_best(self):
        if os.path.exists(BEST_GENE_PATH):
            try:
                with open(BEST_GENE_PATH, "r") as f:
                    data = json.load(f)
                best_gene = data["best_gene"]  # dict 형태
                self.generation = data.get("generation", 1)
                print(f"📂 Loaded best gene from Gen {self.generation}")

                self.agents = [
                    CarAI(*start_coord, best_gene.copy()) if i == 0
                    else CarAI(*start_coord)
                    for i in range(self.population_size)
                ]
                return
            except Exception as e:
                print(f"⚠️ Failed to load best gene: {e}")
        self.agents = [CarAI(*start_coord) for _ in range(self.population_size)]
        print("🧬 Created new random generation")

    # ----------------------------------------
    # 🧠 최고 개체 반환
    # ----------------------------------------
    def get_best(self, path_points):
        best_agent = max(self.agents, key=lambda a: a.fitness(path_points))
        return best_agent.gene, best_agent.fitness(path_points)

    # ----------------------------------------
    # 💾 현재 세대 저장
    # ----------------------------------------
    def save_best(self, path_points):
        best_gene, score = self.get_best(path_points)
        # 유전자를 각도별 키로 변환
        gene_dict = {str(a): best_gene[i] for i, a in enumerate(SENSOR_ANGLES)}
        gene_dict["bias"] = best_gene[len(SENSOR_ANGLES)]

        data = {
            "generation": self.generation,
            "best_gene": gene_dict,
            "score": score
        }
        with open(BEST_GENE_PATH, "w") as f:
            json.dump(data, f, indent=4)
        print(f"💾 Saved best gene (Gen {self.generation}, Score {score:.1f})")

    # ----------------------------------------
    # 🧬 세대 진화
    # ----------------------------------------
    def evolve(self):
        """다양성을 고려한 세대 교체"""
        # 개체별 점수 계산
        scored = [(agent, agent.fitness(track_path_points)) for agent in self.agents]
        scored.sort(key=lambda x: x[1], reverse=True)

        # 상위 30% + 하위 10% 일부 선택
        elite_count = max(2, self.population_size // 3)
        elites = [a.gene for a, _ in scored[:elite_count]]
        extra_randoms = random.sample([a.gene for a, _ in scored[elite_count:]],
                                      max(1, self.population_size // 10))
        parents = elites + extra_randoms

        new_agents = []

        # 상위 2개 엘리트 그대로 유지
        for gene in elites[:2]:
            new_agents.append(CarAI(*start_coord, gene.copy()))

        # 교배 + 돌연변이로 새 개체 생성
        while len(new_agents) < self.population_size:
            parent1 = random.choice(parents)
            parent2 = random.choice(parents)
            child_gene = self.crossover(parent1, parent2)
            self.mutate(child_gene, rate=self.dynamic_mutation_rate())
            new_agents.append(CarAI(*start_coord, child_gene))

        # 새로운 세대로 교체
        self.agents = new_agents
        self.generation += 1
        print(f"🧬 Generation {self.generation} evolved! Diversity preserved ✅")

    # ----------------------------------------
    # 🔀 교배 (Uniform Crossover)
    # ----------------------------------------
    @staticmethod
    def crossover(g1, g2):
        """균등 교차: 각 유전자를 무작위로 부모 중 하나에서 선택"""
        return [random.choice((a, b)) for a, b in zip(g1, g2)]

    # ----------------------------------------
    # 🧪 돌연변이 (강화된 버전)
    # ----------------------------------------
    @staticmethod
    def mutate(gene, rate=0.2):
        """돌연변이: 일부 유전자에 큰 노이즈 추가 또는 완전 재생성"""
        for i in range(len(gene)):
            if random.random() < rate:
                if random.random() < 0.1:
                    # 완전히 새로운 유전자 값
                    gene[i] = random.uniform(-1, 1)
                else:
                    # 기존 값 주변에서 노이즈
                    gene[i] += random.uniform(-0.7, 0.7)
        return gene

    # ----------------------------------------
    # 📈 세대별 동적 돌연변이율
    # ----------------------------------------
    def dynamic_mutation_rate(self):
        """세대가 진행될수록 mutation rate을 점진적으로 감소"""
        base = 0.25  # 초기 돌연변이 확률
        decay = 0.97 ** self.generation
        return max(0.05, base * decay)



# ----------------------------------------
# 🎮 메인 실행
# ----------------------------------------

def main():
    trainer = EvolutionTrainer(population_size=20)
    running = True
    frame_count = 0
    max_frames = 9000
    
    # 카메라 타겟 관련 변수들
    camera_switch_delay = 180  # 1초 (60 FPS 기준)
    last_switch_time = 0
    current_camera_target = None
    try:
        while running:
            frame_count += 1

            # 🎯 이벤트 처리
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    trainer.save_best(track_path_points)
                    pygame.quit()
                    sys.exit()

            # 🚗 모든 에이전트 업데이트
            for agent in trainer.agents:
                agent.update(track, frame_count)


            # 🧩 생존 개체 수 확인
            alive_count = sum(a.car.alive for a in trainer.agents)

            # 🔄 세대 전환 조건
            if alive_count == 0 or frame_count > max_frames:
                trainer.evolve()
                frame_count = 0
                # ✅ 세대 전환 직후 즉시 카메라 타깃 재설정
                alive_agents = [a for a in trainer.agents if a.car.alive]
                trainer.camera_target = random.choice(alive_agents) if alive_agents else trainer.agents[0]

            # 🎯 카메라 타깃: 선두 차량 자동 선택 (딜레이 적용)
            alive_agents = [a for a in trainer.agents if a.car.alive]
            
            # 현재 타겟이 없거나 죽었을 때 새로운 타겟 선택
            if (not current_camera_target or 
                not current_camera_target.car.alive or 
                frame_count - last_switch_time >= camera_switch_delay):
                
                if alive_agents:
                    # 진행도가 가장 높은 차량을 선두로 지정
                    leader = max(alive_agents, key=lambda a: a.fitness(track_path_points))
                    
                    # 타겟이 변경되는 경우에만 시간 업데이트
                    if current_camera_target != leader:
                        current_camera_target = leader
                        last_switch_time = frame_count
                else:
                    current_camera_target = trainer.agents[0]
                    last_switch_time = frame_count
            
            trainer.camera_target = current_camera_target

            # 📸 카메라 좌표 계산
            main_car = trainer.camera_target.car
            camera_x = main_car.rect.centerx - WIDTH // 2
            camera_y = main_car.rect.centery - HEIGHT // 2
            camera_offset = (camera_x, camera_y)

            # 🖼️ 화면 렌더링
            screen.fill(BLACK)
            screen.blit(track, (-camera_offset[0], -camera_offset[1]))

            # 모든 차량 그리기 (차량 내부에 각 차량의 진행도 % 표시)
            for agent in trainer.agents:
                percent = int(agent.progress * 100)
                label = f"{percent}%"
                agent.car.draw(screen, camera_offset, label_text=label)

            # HUD 표시
            font = pygame.font.SysFont(None, 30)
            text = font.render(f"Generation: {trainer.generation} | Alive: {alive_count}", True, WHITE)
            screen.blit(text, (20, 20))

            pygame.display.flip()
            clock.tick(60)

    except KeyboardInterrupt:
        # ⚡ 강제 종료 시 저장
        trainer.save_best(track_path_points)
        pygame.quit()
        sys.exit()



if __name__ == "__main__":
    main()
