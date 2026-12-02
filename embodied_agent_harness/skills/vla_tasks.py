"""Language labels in the dataset referenced by this checkpoint's train_config.json.

Source: lerobot/robocasa_target_human_unified, revision
 a1c7cba1a128f5dd8d3084012ba366d10ce174d9, meta/tasks.parquet.
The LeRobot dataset loader uses the task row's name as item["task"].
"""

TASK_LABELS = (
    'CloseBlenderLid',
    'CloseFridge',
    'CloseToasterOvenDoor',
    'CoffeeSetupMug',
    'NavigateKitchen',
    'OpenCabinet',
    'OpenDrawer',
    'OpenStandMixerHead',
    'PickPlaceCounterToCabinet',
    'PickPlaceCounterToStove',
    'PickPlaceDrawerToCounter',
    'PickPlaceSinkToCounter',
    'PickPlaceToasterToCounter',
    'SlideDishwasherRack',
    'TurnOffStove',
    'TurnOnElectricKettle',
    'TurnOnMicrowave',
    'TurnOnSinkFaucet',
    'ArrangeBreadBasket',
    'ArrangeTea',
    'BreadSelection',
    'CategorizeCondiments',
    'CuttingToolSelection',
    'DeliverStraw',
    'GarnishPancake',
    'GatherTableware',
    'GetToastedBread',
    'HeatKebabSandwich',
    'KettleBoiling',
    'LoadDishwasher',
    'MakeIceLemonade',
    'PackIdenticalLunches',
    'PanTransfer',
    'PortionHotDogs',
    'PreSoakPan',
    'PrepareCoffee',
    'RecycleBottlesByType',
    'RinseSinkBasin',
    'ScrubCuttingBoard',
    'SearingMeat',
    'SeparateFreezerRack',
    'SetUpCuttingStation',
    'StackBowlsCabinet',
    'SteamInMicrowave',
    'StirVegetables',
    'StoreLeftoversInBowl',
    'WaffleReheat',
    'WashFruitColander',
    'WashLettuce',
    'WeighIngredients',
)


def resolve_task_label(episode_task, task_label=""):
    """Select a documented checkpoint label before any physical actions."""
    if not isinstance(task_label,str):
        raise ValueError("task_label must be a checkpoint task label string")
    selected=task_label or episode_task
    if selected not in TASK_LABELS:
        raise ValueError(f"Unknown checkpoint task label: {selected}")
    return selected
