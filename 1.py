import pygame
import math
import random
import sys

pygame.init()

# 기본 설정
WIDTH, HEIGHT = 1000, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI 레이싱 - 유전 알고리즘")

clock = pygame.time.Clock()

# 색상
WHITE = (255, 255, 255)
GRAY = (100, 100, 100)
GREEN = (20, 150, 20)
YELLOW = (255, 255, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)

# 트랙 Surface 생성 (원형 루프)
TRACK_SIZE = 3000
track = pygame.Surface((TRACK_SIZE, TRACK_SIZE))
track.fill(GREEN)

CENTER = TRACK_SIZE // 2
OUTER_RADIUS = 1000
INNER_RADIUS = 700

pygame.draw.circle(track, GRAY, (CENTER, CENTER), OUTER_RADIUS)
pygame.draw.circle(track, GREEN, (CENTER, CENTER), INNER_RADIUS)
pygame.draw.circle(track, WHITE, (CENTER, CENTER), OUTER_RADIUS, 10)
pygame.draw.circle(track, WHITE, (CENTER, CENTER), INNER_RADIUS, 10)


# ----------------------------------------
# 🚗 Car 클래스 (물리 + 센서)
# ----------------------------------------
class Car:
    def __init__(self, x, y):
        self.original_image = pygame.Surface((60, 30), pygame.SRCALPHA)
        pygame.draw.polygon(self.original_image, BLUE, [(0, 0), (60, 15), (0, 30)])
        self.image = self.original_image
        self.rect = self.image.get_rect(center=(x, y))
        self.angle = 0
        self.speed = 0
        self.max_speed = 12
        self.acceleration = 0.25
        self.turn_speed = 3
        self.friction = 0.95
        self.alive = True
        self.distance_traveled = 0

    def update(self, move_input, turn_input):
        if not self.alive:
            return

        # move_input은 음수(후진) 무시 → 0으로 고정
        move_input = max(0, move_input)

        # 속도 업데이트
        if move_input > 0:
            self.speed += self.acceleration
        else:
            # 전진 입력이 없을 때도 아주 약한 관성 유지
            self.speed *= self.friction
            if abs(self.speed) < 0.5:
                self.speed = 0.5  # 완전 정지 방지 (항상 조금씩 전진)

        # 속도 제한
        self.speed = max(0, min(self.speed, self.max_speed))

        # 조향 (속도가 있을 때만)
        if abs(self.speed) > 0.5:
            self.angle -= self.turn_speed * turn_input * (self.speed / self.max_speed)

        # 이동
        rad = math.radians(self.angle)
        self.rect.x += math.cos(rad) * self.speed
        self.rect.y += math.sin(rad) * self.speed
        self.distance_traveled += abs(self.speed)

        # 트랙 이탈 검사
        dx = self.rect.centerx - CENTER
        dy = self.rect.centery - CENTER
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > OUTER_RADIUS or dist < INNER_RADIUS:
            self.alive = False


    def sense(self, track_surface, max_distance=600):
        sensor_angles = [-30, -10, 10, 30]
        distances = []
        for a in sensor_angles:
            total_angle = self.angle + a
            rad = math.radians(total_angle)
            distance = 0
            hit = False

            while distance < max_distance:
                x = int(self.rect.centerx + math.cos(rad) * distance)
                y = int(self.rect.centery + math.sin(rad) * distance)
                if x < 0 or x >= track_surface.get_width() or y < 0 or y >= track_surface.get_height():
                    break
                color = track_surface.get_at((x, y))
                if color == GREEN:
                    hit = True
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
# 🧬 CarAI 클래스 (Car + 유전자)
# ----------------------------------------
class CarAI:
    def __init__(self, x, y, gene=None):
        self.car = Car(x, y)
        if gene:
            self.gene = gene
        else:
            # 유전자 초기화 (10개 실수)
            self.gene = [random.uniform(-1, 1) for _ in range(10)]

    def think(self, sensors):
        # 입력: [s1, s2, s3, s4]
        # 출력: move, turn (각각 tanh)
        w_move = self.gene[0:4]
        b_move = self.gene[4]
        w_turn = self.gene[5:9]
        b_turn = self.gene[9]

        move = sum(w * s for w, s in zip(w_move, sensors)) + b_move
        turn = sum(w * s for w, s in zip(w_turn, sensors)) + b_turn

        # 센서 거리값이 크면(멀리까지 보이면) 안전 → 반응 약하게
        move = math.tanh(move / 3000.0)
        turn = math.tanh(turn / 3000.0)

        return move, turn

    def update(self, track_surface):
        if not self.car.alive:
            return
        sensors = self.car.sense(track_surface)
        move, turn = self.think(sensors)
        self.car.update(move, turn)

    def fitness(self):
        # 기본 점수: 이동 거리
        score = self.car.distance_traveled

        # 정지 패널티: 너무 느리게 움직인 경우 감점
        if self.car.speed < 1.0:
            score *= 0.5

        return score



# ----------------------------------------
# 🧩 EvolutionTrainer 클래스 (학습 제어)
# ----------------------------------------
class EvolutionTrainer:
    def __init__(self, population_size=20):
        self.population_size = population_size
        self.generation = 1
        self.agents = [CarAI(CENTER, CENTER - 850) for _ in range(population_size)]

    def evolve(self):
        # 세대 종료 후 상위 20% 유지 + 교배 + 돌연변이
        scored = [(agent, agent.fitness()) for agent in self.agents]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = [a.gene for a, _ in scored[:max(2, self.population_size // 5)]]

        new_agents = []
        while len(new_agents) < self.population_size:
            parent1 = random.choice(top)
            parent2 = random.choice(top)
            child_gene = self.crossover(parent1, parent2)
            self.mutate(child_gene)
            new_agents.append(CarAI(CENTER, CENTER - 850, child_gene))

        self.agents = new_agents
        self.generation += 1
        print(f"🧬 Generation {self.generation} evolved!")

    @staticmethod
    def crossover(g1, g2):
        point = random.randint(1, len(g1) - 2)
        return g1[:point] + g2[point:]

    @staticmethod
    def mutate(gene, rate=0.1):
        for i in range(len(gene)):
            if random.random() < rate:
                gene[i] += random.uniform(-0.5, 0.5)
        return gene


# ----------------------------------------
# 🎮 메인 실행
# ----------------------------------------
def main():
    trainer = EvolutionTrainer(population_size=5)
    running = True
    frame_count = 0
    max_frames = 2000

    while running:
        frame_count += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # 업데이트
        for agent in trainer.agents:
            agent.update(track)

        # 모든 차량 사망 or 시간 만료 시 다음 세대로
        alive_count = sum(a.car.alive for a in trainer.agents)
        if alive_count == 0 or frame_count > max_frames:
            trainer.evolve()
            frame_count = 0

        # 카메라 타깃이 죽으면 다른 생존 개체로 전환
        if not hasattr(trainer, "camera_target") or not trainer.camera_target.car.alive:
            alive_agents = [a for a in trainer.agents if a.car.alive]
            if alive_agents:
                trainer.camera_target = random.choice(alive_agents)  # 살아있는 차량 중 하나로 전환
            else:
                trainer.camera_target = trainer.agents[0]  # 임시 fallback

        # 카메라 중심
        main_car = trainer.camera_target.car
        camera_x = main_car.rect.centerx - WIDTH // 2
        camera_y = main_car.rect.centery - HEIGHT // 2
        camera_offset = (camera_x, camera_y)

        # 화면 렌더링
        screen.fill(GREEN)
        screen.blit(track, (-camera_offset[0], -camera_offset[1]))

        # 차량 렌더링
        for agent in trainer.agents:
            agent.car.draw(screen, camera_offset)

        # 세대 정보 표시
        font = pygame.font.SysFont(None, 30)
        text = font.render(f"Generation: {trainer.generation} | Alive: {alive_count}", True, WHITE)
        screen.blit(text, (20, 20))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
