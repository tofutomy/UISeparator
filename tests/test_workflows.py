from uisep.services.workflows import (
    birefnet_workflow,
    qwen_edit_workflow,
    qwen_inpaint_workflow,
    qwen_layered_workflow,
    required_node_types,
    sam31_workflow,
)


def test_sam_workflow_uses_native_sam31_and_batch_boxes() -> None:
    boxes = [
        {"x": 1, "y": 2, "width": 30, "height": 40},
        {"x": 50, "y": 60, "width": 70, "height": 80},
    ]
    workflow = sam31_workflow(
        "input.png",
        "sam.safetensors",
        boxes,
        positive_coords=[{"x": 4, "y": 5}],
    )
    sam_nodes = [node for node in workflow.values() if node["class_type"] == "SAM3_Detect"]
    assert len(sam_nodes) == len(boxes)
    assert all(node["inputs"]["refine_iterations"] == 2 for node in sam_nodes)
    assert all(
        isinstance(node["inputs"]["bboxes"], list)
        and len(node["inputs"]["bboxes"]) == 2
        and isinstance(node["inputs"]["bboxes"][0], str)
        for node in sam_nodes
    )
    assert {"PrimitiveBoundingBox", "PrimitiveString", "SAM3_Detect"} <= required_node_types(workflow)
    assert "SaveImage" in required_node_types(workflow)
    prior = birefnet_workflow("input.png", "birefnet.safetensors")
    assert {"LoadBackgroundRemovalModel", "RemoveBackground"} <= required_node_types(prior)


def test_generation_workflows_are_api_format() -> None:
    layered = qwen_layered_workflow("a.png", "u", "c", "v")
    inpaint = qwen_inpaint_workflow("a.png", "m.png", "u", "c", "v", "n", prompt="clean")
    edit = qwen_edit_workflow("a.png", "u", "c", "v", prompt="complete", reference_names=["b.png"])
    assert "EmptyQwenImageLayeredLatentImage" in required_node_types(layered)
    assert layered["2"]["inputs"]["weight_dtype"] == "default"
    assert "ControlNetInpaintingAliMamaApply" in required_node_types(inpaint)
    assert "TextEncodeQwenImageEditPlus" in required_node_types(edit)
    assert all("class_type" in node and "inputs" in node for node in edit.values())
