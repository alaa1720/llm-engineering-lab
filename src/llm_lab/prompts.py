"""Small, dependency-free prompt template primitives."""

from dataclasses import dataclass
from string import Formatter


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A named template with strict variable validation.

    Templates are plain text. Treat user-provided values as untrusted data and
    delimit them clearly in the template; this class does not prevent prompt injection.
    """

    template: str
    required_variables: frozenset[str]

    def __post_init__(self) -> None:
        fields = {
            field for _, field, _, _ in Formatter().parse(self.template) if field is not None
        }
        if fields != set(self.required_variables):
            missing = set(self.required_variables) - fields
            extra = fields - set(self.required_variables)
            raise ValueError(f"Template variables mismatch; missing={missing}, extra={extra}")

    def render(self, **values: str) -> str:
        supplied = set(values)
        required = set(self.required_variables)
        if supplied != required:
            raise ValueError(
                f"Expected variables {sorted(required)}, received {sorted(supplied)}"
            )
        if not all(isinstance(value, str) for value in values.values()):
            raise TypeError("Prompt variables must be strings")
        return self.template.format(**values)
