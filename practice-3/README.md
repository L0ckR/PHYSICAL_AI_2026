# Воспроизведение практики 3

В задаче PandaPickCube манипулятор Franka Panda переносит куб в заданную зону. Эксперт видит состояние симулятора, визуальные политики получают RGB-изображение размером 84 × 84 с камеры на захвате. Одно действие содержит семь приращений суставов и команду захвата.

## Установка

Получите [стартовый проект Практикума](https://git.sourcecraft.dev/practicum/ap-physiclaai-3.git) на коммите `ac5cd20a16693c60f4f2a32442ea7b2aba625b3d`. Скопируйте содержимое этой папки в корень стартового проекта. Так используются исходные сцены, веса эксперта, тесты и зависимости курса. Запустите контейнер по инструкции исходного проекта или установите его зависимости. Все команды ниже выполняются в его корне.

## Демонстрация эксперта

```bash
python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1 --only_success --seed 42 --format npz --save_dir dataset/demo
python visualize_episode.py dataset/demo/episode_0000.npz --out figures/episode_frames.png
python -m pytest -q
```

Для MuJoCo 3.11.0 получился успешный эпизод длиной 28 шагов. В архиве сохранены RGB-наблюдения `uint8 (28, 84, 84, 3)`, действия `float32 (28, 8)`, индикаторы конца эпизода `float32 (28,)` и скалярный признак успеха. Ниже показаны восемь кадров одного эпизода.

![Движение захвата относительно куба](figures/episode_frames.png)

## Ручное управление

В симуляторе выполнена попытка с seed 42. Проверены команды в обе стороны для первых трёх суставов, а также открытие и закрытие захвата. За 600 шагов куб не удалось поднять, конечное расстояние до цели составило 0,182 м. [Журнал попытки](results/manual-trial.json) и [запись эпизода](results/manual-episode.npz).

![Шесть кадров ручной попытки](figures/manual-contact-sheet.png)

## Данные и обучение

Собственные выборки обучения и валидации содержат 1000 и 200 успешных эпизодов. Параметры `--seed 42` и `--seed 100` задают независимые генераторы начальных состояний. В использованном сборе дополнительно сохранены синхронные суставные положения и скорости для практики 4. BC в этой работе обучается только по RGB и действиям.

```bash
python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 --only_success --seed 42 --format lerobot --save_dir dataset/train_1k
python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 --only_success --seed 100 --format lerobot --save_dir dataset/eval
python train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name own_bc_1k --epochs 100 --batch_size 64 --lr 1e-4 --bf16 --frame_cache cuda
```

Опция `--frame_cache cuda` последовательно декодирует LeRobot-видео, сверяет границы эпизодов и загружает кадры на GPU. Режим `--bf16` использует смешанную точность. Начальные ImageNet-веса стандартного ResNet-18 библиотеки timm можно передать локальным файлом через `--encoder_weights`. Для BC-10k используются [чекпоинты и журналы авторов курса](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ).

## Оценка управления

```bash
python inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
python inference.py --checkpoint logs/own_bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python inference.py --checkpoint course_reference/bc_10k/best.pt --model bc --episodes 50 --seed 999
python inference.py --checkpoint course_reference/bc_10k/last.pt --model bc --episodes 50 --seed 999
```

Для двух последних команд распакуйте из курсового архива каталог `checkpoints/bc_10k` в `course_reference/bc_10k`. Каждая оценка использует одинаковые 50 начальных состояний и лимит 600 шагов. Критерий успеха среды требует поднять центр куба выше 0,45 м и приблизить его к цели на расстояние менее 0,05 м.

## Результаты курсовых чекпоинтов

| Политика | Доставки | Подтверждение |
|---|---:|---|
| RL-эксперт | 49/50 | [Журнал](results/mujoco311-rl.txt) |
| BC 10k, лучший по MSE | 41/50 | [Журнал](results/mujoco311-ref10k-best.txt) |
| BC 10k, последняя эпоха | 47/50 | [Журнал](results/mujoco311-ref10k-last.txt) |

## Собственный BC на 1 000 демонстрациях

На Kaggle восстановили состояние модели и Adam после эпохи 35 и завершили эпоху 100. Лучший по MSE чекпоинт выбран на эпохе 97, валидационная MSE 0.036268. На 50 парных стартах с seed 999 BC доставил куб в 39 эпизодах, RL-эксперт — в 49.

[Журнал обучения](results/bc-1k-training.txt) · [Оценка BC](results/bc-1k-rollouts.txt) · [Оценка RL](results/kaggle-rl-rollouts.txt) · [Чекпоинты для инференса](checkpoints/own_bc_1k/)
