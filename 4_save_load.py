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
pygame.display.set_caption("AI 레이싱 - 자동 저장/불러오기 버전")

clock = pygame.time.Clock()

# 색상
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)



# ----------------------------------------
# 트랙 불러오기
# ----------------------------------------
TRACK_SIZE = 3000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK_PATH = os.path.join(BASE_DIR, "track1_30mm.png")
BEST_GENE_PATH = os.path.join(BASE_DIR, "best_gene.json")

TRACK_PATH = os.path.join(BASE_DIR, "track1_30mm.png")
track = pygame.image.load(TRACK_PATH).convert()
track = pygame.transform.scale(track, (TRACK_SIZE, TRACK_SIZE))


START_COORD = 1500, 700


ROAD_COLOR = WHITE
OFFROAD_COLOR = BLACK


# ----------------------------------------
# 전역 센서 설정
# ----------------------------------------
SENSOR_ANGLES = [-50, -30, -10, 10, 30, 50]  # 감지 각도 리스트
MAX_SENSOR_DISTANCE = 600  # 센서 감지 거리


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

    def draw(self, surface, camera_offset):
        if not self.alive:
            return
        rotated_image = pygame.transform.rotate(self.original_image, -self.angle)
        new_rect = rotated_image.get_rect(center=self.rect.center)
        surface.blit(rotated_image,
                     (new_rect.x - camera_offset[0], new_rect.y - camera_offset[1]))


# ----------------------------------------
# 🧠 CarAI 클래스
# ----------------------------------------
class CarAI:
    def __init__(self, x, y, gene=None):
        self.car = Car(x, y)
        self.num_sensors = len(SENSOR_ANGLES)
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

    def update(self, track_surface):
        if not self.car.alive:
            return
        sensors = self.car.sense(track_surface)
        turn = self.think(sensors)
        self.car.update(turn, track_surface)

    def fitness(self):
        score = self.car.distance_traveled
        if not self.car.alive:
            score *= 0.8
        return score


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
                    CarAI(*START_COORD, best_gene.copy()) if i == 0
                    else CarAI(*START_COORD)
                    for i in range(self.population_size)
                ]
                return
            except Exception as e:
                print(f"⚠️ Failed to load best gene: {e}")
        self.agents = [CarAI(*START_COORD) for _ in range(self.population_size)]
        print("🧬 Created new random generation")

    # ----------------------------------------
    # 🧠 최고 개체 반환
    # ----------------------------------------
    def get_best(self):
        best_agent = max(self.agents, key=lambda a: a.fitness())
        return best_agent.gene, best_agent.fitness()

    # ----------------------------------------
    # 💾 현재 세대 저장
    # ----------------------------------------
    def save_best(self):
        best_gene, score = self.get_best()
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
        scored = [(agent, agent.fitness()) for agent in self.agents]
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
            new_agents.append(CarAI(*START_COORD, gene.copy()))

        # 교배 + 돌연변이로 새 개체 생성
        while len(new_agents) < self.population_size:
            parent1 = random.choice(parents)
            parent2 = random.choice(parents)
            child_gene = self.crossover(parent1, parent2)
            self.mutate(child_gene, rate=self.dynamic_mutation_rate())
            new_agents.append(CarAI(*START_COORD, child_gene))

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
# ----------------------------------------
# 🎮 메인 실행
# ----------------------------------------
def main():
    trainer = EvolutionTrainer(population_size=20)
    running = True
    frame_count = 0
    max_frames = 2000

    try:
        while running:
            frame_count += 1

            # 🎯 이벤트 처리
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    trainer.save_best()
                    pygame.quit()
                    sys.exit()

            # 🚗 모든 에이전트 업데이트
            for agent in trainer.agents:
                agent.update(track)

            # 🧩 생존 개체 수 확인
            alive_count = sum(a.car.alive for a in trainer.agents)

            # 🔄 세대 전환 조건
            if alive_count == 0 or frame_count > max_frames:
                trainer.evolve()
                frame_count = 0

                # ✅ 세대 전환 직후 즉시 카메라 타깃 재설정
                alive_agents = [a for a in trainer.agents if a.car.alive]
                trainer.camera_target = random.choice(alive_agents) if alive_agents else trainer.agents[0]

            # 🎥 카메라 타깃 유지 / 교체 로직
            alive_agents = [a for a in trainer.agents if a.car.alive]
            if not alive_agents:
                # 모두 사망 시, 첫 번째 차량으로 fallback
                trainer.camera_target = trainer.agents[0]
            else:
                # 타깃이 없거나 죽었으면 새 생존 차량 선택
                if not hasattr(trainer, "camera_target") or not trainer.camera_target.car.alive:
                    trainer.camera_target = random.choice(alive_agents)

            # 📸 카메라 좌표 계산
            main_car = trainer.camera_target.car
            camera_x = main_car.rect.centerx - WIDTH // 2
            camera_y = main_car.rect.centery - HEIGHT // 2
            camera_offset = (camera_x, camera_y)

            # 🖼️ 화면 렌더링
            screen.fill(BLACK)
            screen.blit(track, (-camera_offset[0], -camera_offset[1]))

            # 모든 차량 그리기
            for agent in trainer.agents:
                agent.car.draw(screen, camera_offset)

            # HUD 표시
            font = pygame.font.SysFont(None, 30)
            text = font.render(f"Generation: {trainer.generation} | Alive: {alive_count}", True, WHITE)
            screen.blit(text, (20, 20))

            pygame.display.flip()
            clock.tick(60)

    except KeyboardInterrupt:
        # ⚡ 강제 종료 시 저장
        trainer.save_best()
        pygame.quit()
        sys.exit()



if __name__ == "__main__":
    main()
