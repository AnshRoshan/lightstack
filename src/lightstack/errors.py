"""Exception hierarchy."""


class LightStackError(Exception):
    pass


class ConfigError(LightStackError):
    pass


class ProviderError(LightStackError):
    pass


class StoreError(LightStackError):
    pass


class ToolError(LightStackError):
    pass
