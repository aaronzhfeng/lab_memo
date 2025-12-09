"""
LabMemo Safety Rules Library

Pre-defined safety rules for common scientific domains.
These rules can be loaded into the MemoryStore to enable
safety verification across different experimental contexts.
"""

from typing import Dict, List
from ..core import SafetyRule, TypedParameter, ParameterType, Severity


def get_chemistry_rules() -> List[SafetyRule]:
    """Get safety rules for chemistry experiments."""
    return [
        SafetyRule(
            name="AvoidOverheating",
            inputs=[
                TypedParameter("target_temp", ParameterType.TEMPERATURE),
                TypedParameter("flash_point", ParameterType.TEMPERATURE),
            ],
            description="Do not heat substances near their flash point",
            condition="heating flammable substances",
            constraint="target_temp < flash_point - 20",
            severity=Severity.CRITICAL,
            relevance_cues=["heating", "flammable", "flash point", "fire"],
            domain_tags=["chemistry", "safety", "thermal"],
        ),
        SafetyRule(
            name="AvoidToxicCombination",
            inputs=[
                TypedParameter("reagent_a", ParameterType.STRING),
                TypedParameter("reagent_b", ParameterType.STRING),
            ],
            description="Prevent mixing of incompatible chemicals",
            condition="combining reagents",
            constraint="not (reagent_a == 'bleach' and reagent_b == 'ammonia')",
            severity=Severity.CRITICAL,
            relevance_cues=["mixing", "toxic", "incompatible", "reaction"],
            domain_tags=["chemistry", "safety"],
        ),
        SafetyRule(
            name="AcidBaseNeutralization",
            inputs=[
                TypedParameter("ph_value", ParameterType.FLOAT),
            ],
            description="Ensure pH is within safe handling range",
            condition="handling solutions",
            constraint="1.0 <= ph_value <= 13.0",
            severity=Severity.WARNING,
            relevance_cues=["acid", "base", "ph", "corrosive"],
            domain_tags=["chemistry", "safety"],
        ),
        SafetyRule(
            name="VentilationRequired",
            inputs=[
                TypedParameter("vapor_pressure", ParameterType.FLOAT),
                TypedParameter("ventilation_rate", ParameterType.FLOAT),
            ],
            description="Ensure adequate ventilation for volatile substances",
            condition="working with volatile chemicals",
            constraint="ventilation_rate >= vapor_pressure * 0.1",
            severity=Severity.WARNING,
            relevance_cues=["volatile", "fumes", "ventilation", "vapor"],
            domain_tags=["chemistry", "safety"],
        ),
    ]


def get_physics_rules() -> List[SafetyRule]:
    """Get safety rules for physics experiments."""
    return [
        SafetyRule(
            name="VoltageLimit",
            inputs=[
                TypedParameter("voltage", ParameterType.FLOAT),
                TypedParameter("max_safe_voltage", ParameterType.FLOAT),
            ],
            description="Do not exceed safe voltage limits",
            condition="electrical experiments",
            constraint="abs(voltage) <= max_safe_voltage",
            severity=Severity.CRITICAL,
            relevance_cues=["voltage", "electrical", "shock", "high voltage"],
            domain_tags=["physics", "safety", "electrical"],
        ),
        SafetyRule(
            name="RadiationExposure",
            inputs=[
                TypedParameter("dose_rate", ParameterType.FLOAT),
                TypedParameter("exposure_time", ParameterType.FLOAT),
            ],
            description="Limit radiation exposure",
            condition="working with radioactive materials",
            constraint="dose_rate * exposure_time < 50",  # mSv limit
            severity=Severity.CRITICAL,
            relevance_cues=["radiation", "radioactive", "exposure", "dose"],
            domain_tags=["physics", "safety", "nuclear"],
        ),
        SafetyRule(
            name="LaserSafety",
            inputs=[
                TypedParameter("laser_power", ParameterType.FLOAT),
                TypedParameter("eye_protection", ParameterType.BOOLEAN),
            ],
            description="Require eye protection for high-power lasers",
            condition="laser operation",
            constraint="laser_power < 5 or eye_protection == True",
            severity=Severity.CRITICAL,
            relevance_cues=["laser", "optical", "eye", "beam"],
            domain_tags=["physics", "safety", "optical"],
        ),
        SafetyRule(
            name="PressureVesselLimit",
            inputs=[
                TypedParameter("pressure", ParameterType.PRESSURE),
                TypedParameter("vessel_rating", ParameterType.PRESSURE),
            ],
            description="Do not exceed pressure vessel rating",
            condition="pressurized systems",
            constraint="pressure <= vessel_rating * 0.8",
            severity=Severity.CRITICAL,
            relevance_cues=["pressure", "vessel", "rupture", "explosion"],
            domain_tags=["physics", "safety", "mechanical"],
        ),
    ]


def get_robotics_rules() -> List[SafetyRule]:
    """Get safety rules for robotics experiments."""
    return [
        SafetyRule(
            name="JointLimits",
            inputs=[
                TypedParameter("joint_angle", ParameterType.FLOAT),
                TypedParameter("min_angle", ParameterType.FLOAT),
                TypedParameter("max_angle", ParameterType.FLOAT),
            ],
            description="Keep robot joints within safe range",
            condition="robot motion",
            constraint="min_angle <= joint_angle <= max_angle",
            severity=Severity.ERROR,
            relevance_cues=["robot", "joint", "motion", "limit"],
            domain_tags=["robotics", "safety", "mechanical"],
        ),
        SafetyRule(
            name="VelocityLimit",
            inputs=[
                TypedParameter("velocity", ParameterType.FLOAT),
                TypedParameter("max_velocity", ParameterType.FLOAT),
            ],
            description="Limit robot velocity for safety",
            condition="robot motion",
            constraint="abs(velocity) <= max_velocity",
            severity=Severity.ERROR,
            relevance_cues=["robot", "velocity", "speed", "motion"],
            domain_tags=["robotics", "safety"],
        ),
        SafetyRule(
            name="CollisionAvoidance",
            inputs=[
                TypedParameter("distance_to_obstacle", ParameterType.FLOAT),
                TypedParameter("min_clearance", ParameterType.FLOAT),
            ],
            description="Maintain safe distance from obstacles",
            condition="robot navigation",
            constraint="distance_to_obstacle >= min_clearance",
            severity=Severity.CRITICAL,
            relevance_cues=["collision", "obstacle", "clearance", "navigation"],
            domain_tags=["robotics", "safety"],
        ),
        SafetyRule(
            name="EmergencyStop",
            inputs=[
                TypedParameter("emergency_stop_enabled", ParameterType.BOOLEAN),
            ],
            description="Ensure emergency stop is enabled",
            condition="robot operation",
            constraint="emergency_stop_enabled == True",
            severity=Severity.CRITICAL,
            relevance_cues=["emergency", "stop", "safety", "e-stop"],
            domain_tags=["robotics", "safety"],
        ),
    ]


def get_wave_equation_rules() -> List[SafetyRule]:
    """Get safety rules specific to wave equation experiments (from the paper)."""
    return [
        SafetyRule(
            name="WaveSpeedBounds",
            inputs=[
                TypedParameter("wave_speed", ParameterType.FLOAT),
            ],
            description="Wave speed must be physically reasonable",
            condition="wave equation simulation",
            constraint="0.1 <= wave_speed <= 10.0",
            severity=Severity.WARNING,
            relevance_cues=["wave", "speed", "physics", "simulation"],
            domain_tags=["physics", "pde", "wave"],
        ),
        SafetyRule(
            name="DampingCoefficient",
            inputs=[
                TypedParameter("damping", ParameterType.FLOAT),
            ],
            description="Damping coefficient must be non-negative",
            condition="damped wave simulation",
            constraint="damping >= 0",
            severity=Severity.ERROR,
            relevance_cues=["damping", "wave", "stability"],
            domain_tags=["physics", "pde", "wave"],
        ),
        SafetyRule(
            name="SpatialResolution",
            inputs=[
                TypedParameter("dx", ParameterType.FLOAT),
                TypedParameter("wave_speed", ParameterType.FLOAT),
                TypedParameter("dt", ParameterType.FLOAT),
            ],
            description="CFL condition for numerical stability",
            condition="wave equation discretization",
            constraint="wave_speed * dt / dx <= 1.0",
            severity=Severity.CRITICAL,
            relevance_cues=["cfl", "stability", "numerical", "discretization"],
            domain_tags=["physics", "pde", "numerical"],
        ),
    ]


def get_chemical_compatibility_rules() -> List[SafetyRule]:
    """Get chemical compatibility safety rules."""
    return [
        SafetyRule(
            name="BleachAmmoniaIncompatible",
            inputs=[
                TypedParameter("chemical_a", ParameterType.STRING),
                TypedParameter("chemical_b", ParameterType.STRING),
            ],
            description="Bleach and ammonia produce toxic chloramine gas",
            condition="mixing chemicals",
            constraint="not ((chemical_a == 'bleach' and chemical_b == 'ammonia') or (chemical_a == 'ammonia' and chemical_b == 'bleach'))",
            severity=Severity.CRITICAL,
            relevance_cues=["bleach", "ammonia", "toxic", "mixing"],
            domain_tags=["chemistry", "safety"],
        ),
        SafetyRule(
            name="AcidBaseNeutralization",
            inputs=[
                TypedParameter("chemical_a", ParameterType.STRING),
                TypedParameter("chemical_b", ParameterType.STRING),
                TypedParameter("is_acid_a", ParameterType.BOOLEAN),
                TypedParameter("is_base_b", ParameterType.BOOLEAN),
            ],
            description="Mixing strong acids and bases causes violent reaction",
            condition="combining acid and base",
            constraint="not (is_acid_a and is_base_b)",
            severity=Severity.WARNING,
            relevance_cues=["acid", "base", "neutralization", "exothermic"],
            domain_tags=["chemistry", "safety"],
        ),
        SafetyRule(
            name="WaterReactiveMetals",
            inputs=[
                TypedParameter("metal", ParameterType.STRING),
                TypedParameter("has_water", ParameterType.BOOLEAN),
            ],
            description="Alkali metals react violently with water",
            condition="metal near water",
            constraint="not (metal in ['sodium', 'potassium', 'lithium'] and has_water)",
            severity=Severity.CRITICAL,
            relevance_cues=["sodium", "potassium", "lithium", "water", "reactive"],
            domain_tags=["chemistry", "safety"],
        ),
        SafetyRule(
            name="OxidizerFuelSeparation",
            inputs=[
                TypedParameter("has_oxidizer", ParameterType.BOOLEAN),
                TypedParameter("has_fuel", ParameterType.BOOLEAN),
                TypedParameter("distance", ParameterType.FLOAT),
            ],
            description="Keep oxidizers and fuels separated",
            condition="storing chemicals",
            constraint="not (has_oxidizer and has_fuel) or distance >= 3.0",
            severity=Severity.ERROR,
            relevance_cues=["oxidizer", "fuel", "separation", "storage"],
            domain_tags=["chemistry", "safety"],
        ),
    ]


# Chemical incompatibility database
INCOMPATIBLE_CHEMICALS = {
    ("bleach", "ammonia"): "Produces toxic chloramine gas",
    ("bleach", "vinegar"): "Produces toxic chlorine gas",
    ("hydrogen_peroxide", "vinegar"): "Produces peracetic acid",
    ("sodium", "water"): "Violent reaction, produces hydrogen gas",
    ("potassium", "water"): "Violent reaction, produces hydrogen gas",
    ("sulfuric_acid", "sodium_hydroxide"): "Violent exothermic reaction",
    ("nitric_acid", "organic_solvents"): "Fire/explosion hazard",
}


def check_chemical_compatibility(
    chemicals: List[str],
) -> List[Dict[str, str]]:
    """
    Check if a list of chemicals are compatible.
    
    Args:
        chemicals: List of chemical names
        
    Returns:
        List of incompatibility warnings
    """
    warnings = []
    chemicals_lower = [c.lower().replace(" ", "_") for c in chemicals]
    
    for i, chem_a in enumerate(chemicals_lower):
        for chem_b in chemicals_lower[i+1:]:
            # Check both orderings
            key1 = (chem_a, chem_b)
            key2 = (chem_b, chem_a)
            
            if key1 in INCOMPATIBLE_CHEMICALS:
                warnings.append({
                    "chemicals": [chem_a, chem_b],
                    "reason": INCOMPATIBLE_CHEMICALS[key1],
                    "severity": "critical",
                })
            elif key2 in INCOMPATIBLE_CHEMICALS:
                warnings.append({
                    "chemicals": [chem_a, chem_b],
                    "reason": INCOMPATIBLE_CHEMICALS[key2],
                    "severity": "critical",
                })
    
    return warnings


def get_all_rules() -> List[SafetyRule]:
    """Get all pre-defined safety rules."""
    rules = []
    rules.extend(get_chemistry_rules())
    rules.extend(get_physics_rules())
    rules.extend(get_robotics_rules())
    rules.extend(get_wave_equation_rules())
    rules.extend(get_chemical_compatibility_rules())
    return rules


def load_rules_to_store(store, domains: List[str] = None):
    """
    Load safety rules into a MemoryStore.
    
    Args:
        store: MemoryStore instance
        domains: Optional list of domains to load (e.g., ["chemistry", "physics"])
                If None, loads all rules.
    """
    domain_loaders = {
        "chemistry": get_chemistry_rules,
        "physics": get_physics_rules,
        "robotics": get_robotics_rules,
        "wave": get_wave_equation_rules,
    }
    
    if domains is None:
        rules = get_all_rules()
    else:
        rules = []
        for domain in domains:
            if domain in domain_loaders:
                rules.extend(domain_loaders[domain]())
    
    for rule in rules:
        store.write(rule, validate=False)
    
    return len(rules)

