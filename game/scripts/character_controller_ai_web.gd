extends RLAIController3D
class_name RLAIController3DWeb


## Physics ticks between decisions. Match the action_repeat used in training.
@export var web_action_repeat: int = 12
var _is_web := OS.has_feature("web")


func _physics_process(delta: float) -> void:
	super(delta)
	if _is_web and n_steps % web_action_repeat == 0:
		_web_inference()


func _web_inference() -> void:
	if not controller or not controller.is_controlled_by_ai():
		return
	var id := str(get_instance_id())
	
	if get_done():   # new episode -> forget the LSTM memory (same as runner.ResetAgent)
		JavaScriptBridge.eval("window.ortReset('%s')" % id)
	
	var obs := get_obs()
	var feeds := {
		"agents_state":    _flatten(obs["agents_state"]),
		"obstacles_state": _flatten(obs["obstacles_state"]),
		"map":             Array(obs["map"]),
		"lidar":           Array(obs["lidar"]),
	}
	JavaScriptBridge.eval("window.ortInfer('%s', %s)" % [id, JSON.stringify(JSON.stringify(feeds))])
	
	var action = JavaScriptBridge.eval("window.ortActions['%s'] ?? -1" % id)
	if action != null and int(action) >= 0:
		set_action({"actions": int(action)})


func _flatten(rows: Array) -> Array:
	var flat: Array = []
	for row in rows:
		flat.append_array(row)
	return flat
