class ServiceError(Exception):
    """An upstream failure with a status and a message that is safe to show the client."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail
