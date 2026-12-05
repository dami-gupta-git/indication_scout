"""A candidate disease for one run, and the Open Targets IDs merged into it."""

from typing import Literal

from pydantic import BaseModel, model_validator

DiseaseSource = Literal["competitor", "mechanism", "both"]


class Disease(BaseModel):
    """One candidate disease for one run, shown as one card; a merge folds other Disease objects into it."""

    # Unique within a run: "C0001", … for competitor diseases, "M0001", … for mechanism diseases. Not stable across runs.
    internal_id: str
    name: str = ""
    # Open Targets ID of every disease merged into this one, in merge order; the first is the disease it was created as.
    ot_ids: list[str] = []
    # Names of the diseases merged into this one.
    aliases: list[str] = []
    source: DiseaseSource

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

    def absorb(self, other: "Disease") -> None:
        """Take the other disease's Open Targets IDs and names; the source becomes "both" when the two differ."""
        self.ot_ids = list(dict.fromkeys([*self.ot_ids, *other.ot_ids]))
        self.aliases = list(
            dict.fromkeys(
                n
                for n in [*self.aliases, other.name, *other.aliases]
                if n and n != self.name
            )
        )
        if other.source != self.source:
            self.source = "both"
