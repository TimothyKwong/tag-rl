extends Camera3D
class_name RLCamera3D


@onready var main_camera: Camera3D = $/root/Game/GameWorld/Camera3D


func _ready() -> void:
	if main_camera:
		_sync_camera_settings.call_deferred(main_camera, self)
	else:
		push_error("[RLCamera3D] No main_camera assigned!")


func _sync_camera_settings(source_cam: Camera3D, target_cam: Camera3D) -> void:
	target_cam.global_transform = source_cam.global_transform
	target_cam.scale = source_cam.scale
	target_cam.keep_aspect = source_cam.keep_aspect
	target_cam.projection = source_cam.projection
	target_cam.size = source_cam.size - _get_size_offset(source_cam, target_cam)
	target_cam.near = source_cam.near
	target_cam.far = source_cam.far


## Calculates how much to reduce the orthogonal camera size to zoom in on the platform.
## Otherwise the viewport's platform-to-background ratio is higher than desired.
func _get_size_offset(source_cam: Camera3D, target_cam: Camera3D) -> float:
	var base_width = ProjectSettings.get_setting("display/window/size/viewport_width")
	var base_height = ProjectSettings.get_setting("display/window/size/viewport_height")
	var main_aspect = float(base_width) / float(base_height) # 1280/648 = 1.975
	var rl_vp_size = target_cam.get_viewport().size
	var rl_aspect = float(rl_vp_size.x) / float(rl_vp_size.y) # 128/128 = 1.0
	var aspect_difference = main_aspect - rl_aspect
	var denom = 2.0 * main_aspect
	# Scale the subtraction factor based on the main camera's base size.
	# For size 20: 20 * (0.975 / 3.9) = 20 * 0.25 = 5.0
	# This outputs 5.0 when main size is 20.
	return source_cam.size * (aspect_difference / denom)
