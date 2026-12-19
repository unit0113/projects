import pygame
from random import uniform
from math import log

WIDTH = 1800
HEIGHT = 1200
RED_BOTTOM = (255, 107, 107)
RED_GRAD_START = (173, 53, 56)
BACKGROUND = (31, 36, 39)
BLUE_GRAD_END = (53, 180, 217)
SPARK_COLOR = (200, 46, 56)
TOP_BOTTOM_BAR_HEIGHT = 10
SPARK_MAX_START_SIZE = 6
SPARK_DECAY_TIME = 3
SPARK_SPEED_Y = 50
SPARK_SPEED_X = 10
SPARKS_PER_SECOND = 350


class Background:
    def __init__(self, display_surface):
        self.display_surface = display_surface

        # Red
        self.red_rect_surf = pygame.Surface(
            (WIDTH, TOP_BOTTOM_BAR_HEIGHT), pygame.SRCALPHA
        )
        self.red_rect_surf.fill((*RED_BOTTOM, 175))

        # Gradients
        self.red_gradient()
        self.blue_gradient()

    def red_gradient(self):
        self.red_grad_rect = pygame.Rect(
            0, 3 * HEIGHT // 4, WIDTH, HEIGHT // 4 - TOP_BOTTOM_BAR_HEIGHT
        )
        self.gradient_surf_red = pygame.Surface((1, 2), pygame.SRCALPHA)
        self.gradient_surf_red.set_at((0, 1), (*RED_GRAD_START, 100))
        self.gradient_surf_red.set_at((0, 0), (*BACKGROUND, 0))

        # Stretch to make gradient
        self.gradient_surf_red = pygame.transform.smoothscale(
            self.gradient_surf_red,
            (self.red_grad_rect.width, self.red_grad_rect.height),
        )

    def blue_gradient(self):
        self.blue_grad_rect = pygame.Rect(0, TOP_BOTTOM_BAR_HEIGHT, WIDTH, HEIGHT // 3)
        self.gradient_surf_blue = pygame.Surface((1, 2), pygame.SRCALPHA)
        self.gradient_surf_blue.set_at((0, 1), (*BACKGROUND, 100))
        self.gradient_surf_blue.set_at((0, 0), (*BLUE_GRAD_END, 0))

        # Stretch to make gradient
        self.gradient_surf_blue = pygame.transform.smoothscale(
            self.gradient_surf_blue,
            (self.blue_grad_rect.width, self.blue_grad_rect.height),
        )

    def draw(self):
        self.display_surface.fill(BACKGROUND)
        self.display_surface.blit(
            self.red_rect_surf, (0, HEIGHT - TOP_BOTTOM_BAR_HEIGHT)
        )
        self.display_surface.blit(self.gradient_surf_red, self.red_grad_rect)
        self.display_surface.blit(self.gradient_surf_blue, self.blue_grad_rect)


class Spark(pygame.sprite.Sprite):
    def __init__(self, groups):
        super().__init__(groups)
        self.timer = 0
        self.dimension = uniform(2, SPARK_MAX_START_SIZE)
        self.rect = pygame.FRect(
            uniform(0, WIDTH), HEIGHT, self.dimension, self.dimension
        )
        self.image = pygame.Surface(self.rect.size)
        self.image.fill(SPARK_COLOR)

    def update(self, dt):
        self.timer += dt

        # Size update
        if self.timer > SPARK_DECAY_TIME:
            if self.dimension <= 1:
                self.kill()
            else:
                self.timer -= SPARK_DECAY_TIME
                self.dimension -= 1
                self.rect.width, self.rect.height = self.dimension, self.dimension
                self.image = pygame.Surface(self.rect.size)
                self.image.fill(SPARK_COLOR)

        # Movement rand walk
        self.rect.y -= SPARK_SPEED_Y * dt / log(self.dimension + 1)
        self.rect.x += SPARK_SPEED_X * dt * uniform(-5, 5)


def main():
    pygame.init()
    display_surface = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Fire")
    clock = pygame.time.Clock()
    background = Background(display_surface)

    spark_group = pygame.sprite.Group()

    while True:
        dt = clock.tick() / 1000
        background.draw()

        # Event Loop
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        spark_group.update(dt)
        # Maintain number of sparks
        sparks_per_tick = int(SPARKS_PER_SECOND * dt)
        for _ in range(sparks_per_tick):
            spark = Spark(spark_group)
            spark_group.add(spark)

        spark_group.draw(display_surface)
        pygame.display.update()


if __name__ == "__main__":
    main()
