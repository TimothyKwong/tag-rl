class_name DebugUtils
extends Object

static func print_agents_summary(tag: String, agents: Array) -> void:
	print("--- [%s] AGENTS SUMMARY ---" % [tag])
	for agent in agents:
		var player_status = "Yes" if agent.controller.is_player() else "No"
		var role_name = GlobalConfig.EntityRole.keys()[agent.role]
		print("Character -> Color: %s | Role: %s | Is Player: %s" % [
			agent.color,
			role_name,
			player_status
		])
	print()
