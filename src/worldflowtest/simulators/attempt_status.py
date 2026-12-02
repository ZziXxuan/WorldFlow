"""Typed, observed native attempt status; never infer status from message text."""


class IncompleteNominalControl(RuntimeError):
    def __init__(self, scene_id: str, incomplete_calls: int, message: str):
        super().__init__(message)
        self.scene_id = scene_id
        self.incomplete_calls = incomplete_calls
