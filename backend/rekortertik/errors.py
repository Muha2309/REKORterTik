class RekorterError(Exception):
    """Ошибка с понятным пользователю текстом."""


class JobInterrupted(Exception):
    """Задачу попросили остановиться: пауза или отмена."""
