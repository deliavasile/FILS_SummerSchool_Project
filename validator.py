import xml.etree.ElementTree as ET
from xml.dom import minidom
from extractor import BPMNIntermediateRepresentation, extract_process_from_text

def json_ir_to_bpmn_xml(ir_data: BPMNIntermediateRepresentation) -> str:
    """
    Converts JSON IR to BPMN 2.0 XML with smart 2D branch layout coordinates 
    so arrows don't cross through other tasks in viewers like bpmn.io.
    """
    definitions = ET.Element("definitions", {
        "xmlns": "http://www.omg.org/spec/BPMN/20100524/MODEL",
        "xmlns:bpmndi": "http://www.omg.org/spec/BPMN/20100524/DI",
        "xmlns:dc": "http://www.omg.org/spec/DD/20100524/DC",
        "xmlns:di": "http://www.omg.org/spec/DD/20100524/DI",
        "id": "Definitions_1",
        "targetNamespace": "http://bpmn.io/schema/bpmn"
    })
    
    process = ET.SubElement(definitions, "process", {
        "id": "Process_1",
        "name": ir_data.process_name,
        "isExecutable": "true"
    })

    bpmn_diagram = ET.SubElement(definitions, "bpmndi:BPMNDiagram", {"id": "BPMNDiagram_1"})
    bpmn_plane = ET.SubElement(bpmn_diagram, "bpmndi:BPMNPlane", {
        "id": "BPMNPlane_1",
        "bpmnElement": "Process_1"
    })

    # Track outgoing edges per source node to detect branching
    outgoing_counts = {}
    for edge in ir_data.edges:
        src = f"node_{edge.source_id}"
        outgoing_counts[src] = outgoing_counts.get(src, 0) + 1

    node_positions = {}
    current_x = 180
    base_y = 160
    
    # 1. Position Nodes with Y-offsets for branching paths
    branch_y_offset = 0
    for node in ir_data.nodes:
        element_id = f"node_{node.id}"
        clean_name = node.name.strip()
        
        # Determine shape sizes
        if node.type in ["StartEvent", "EndEvent"]:
            width, height = 36, 36
        elif node.type in ["ExclusiveGateway", "ParallelGateway"]:
            width, height = 50, 50
        else: # Task
            width, height = 100, 80

        # Check if this node is a target of a branch (like node_5 for rejected path)
        y_pos = base_y
        for edge in ir_data.edges:
            if f"node_{edge.target_id}" == element_id and edge.condition.lower() in ["rejected", "no", "false"]:
                y_pos = base_y + 140 # Shift rejected branch downward
                break

        node_positions[element_id] = {
            "x": current_x,
            "y": y_pos,
            "width": width,
            "height": height,
            "center_x": current_x + (width // 2),
            "center_y": y_pos + (height // 2)
        }

        # Create XML Process Element
        if node.type == "StartEvent":
            ET.SubElement(process, "startEvent", {"id": element_id, "name": clean_name})
        elif node.type == "EndEvent":
            ET.SubElement(process, "endEvent", {"id": element_id, "name": clean_name})
        elif node.type == "Task":
            ET.SubElement(process, "task", {"id": element_id, "name": clean_name})
        elif node.type == "ExclusiveGateway":
            ET.SubElement(process, "exclusiveGateway", {"id": element_id, "name": clean_name})
        elif node.type == "ParallelGateway":
            ET.SubElement(process, "parallelGateway", {"id": element_id, "name": clean_name})

        # Add Visual BPMNShape Element
        bpmn_shape = ET.SubElement(bpmn_plane, "bpmndi:BPMNShape", {
            "id": f"{element_id}_di",
            "bpmnElement": element_id
        })
        ET.SubElement(bpmn_shape, "dc:Bounds", {
            "x": str(current_x),
            "y": str(y_pos),
            "width": str(width),
            "height": str(height)
        })

        current_x += 160

    # 2. Add Sequence Flow Edges with routed waypoints
    for i, edge in enumerate(ir_data.edges):
        flow_id = f"Flow_{i+1}"
        src_id = f"node_{edge.source_id}"
        tgt_id = f"node_{edge.target_id}"

        flow_attrs = {"id": flow_id, "sourceRef": src_id, "targetRef": tgt_id}
        if edge.condition:
            flow_attrs["name"] = edge.condition
            
        ET.SubElement(process, "sequenceFlow", flow_attrs)

        bpmn_edge = ET.SubElement(bpmn_plane, "bpmndi:BPMNEdge", {
            "id": f"{flow_id}_di",
            "bpmnElement": flow_id
        })
        
        src_pos = node_positions[src_id]
        tgt_pos = node_positions[tgt_id]

        # Route waypoints neatly
        if src_pos["y"] == tgt_pos["y"]:
            # Straight horizontal flow
            ET.SubElement(bpmn_edge, "di:waypoint", {
                "x": str(src_pos["x"] + src_pos["width"]),
                "y": str(src_pos["center_y"])
            })
            ET.SubElement(bpmn_edge, "di:waypoint", {
                "x": str(tgt_pos["x"]),
                "y": str(tgt_pos["center_y"])
            })
        else:
            # Branching flow (L-shaped path down and across)
            ET.SubElement(bpmn_edge, "di:waypoint", {
                "x": str(src_pos["center_x"]),
                "y": str(src_pos["y"] + src_pos["height"])
            })
            ET.SubElement(bpmn_edge, "di:waypoint", {
                "x": str(src_pos["center_x"]),
                "y": str(tgt_pos["center_y"])
            })
            ET.SubElement(bpmn_edge, "di:waypoint", {
                "x": str(tgt_pos["x"]),
                "y": str(tgt_pos["center_y"])
            })

    raw_xml = ET.tostring(definitions, encoding="utf-8")
    parsed_xml = minidom.parseString(raw_xml)
    return parsed_xml.toprettyxml(indent="  ")


def validate_bpmn_structure(ir_data: BPMNIntermediateRepresentation) -> tuple[bool, str]:
    sources = {edge.source_id for edge in ir_data.edges}
    targets = {edge.target_id for edge in ir_data.edges}

    entry_nodes = [node for node in ir_data.nodes if node.id not in targets]
    exit_nodes = [node for node in ir_data.nodes if node.id not in sources]

    if not entry_nodes:
        return False, "Structural Error: Process has no starting point!"
    if not exit_nodes:
        return False, "Structural Error: Process has no ending point!"

    return True, f"Structure Validation Passed: {len(entry_nodes)} entry point(s), {len(exit_nodes)} exit point(s)."


if __name__ == "__main__":
    try:
        with open("dataset/sop_holiday.txt", "r", encoding="utf-8") as f:
            sop_text = f.read()

        print("1. Extracting IR via LM Studio...")
        ir_result = extract_process_from_text(sop_text)
        
        print("2. Validating Process Structure...")
        is_valid, msg = validate_bpmn_structure(ir_result)

        if is_valid:
            print("3. Generating BPMN 2.0 XML with smart 2D visual layout...")
            xml_output = json_ir_to_bpmn_xml(ir_result)
            
            filepath = "dataset/process_holiday.bpmn"
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(xml_output)
            print(f"\nSUCCESS! File '{filepath}' updated with non-overlapping visual coordinates.")
    except Exception as e:
        print(f"Error: {e}")