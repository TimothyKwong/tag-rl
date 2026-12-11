shader_type sky;

uniform vec4 grid_color : source_color = vec4(1.0, 0.67, 0.65, 1.0); // Base background / Peach
uniform vec4 line_color : source_color = vec4(0.78, 0.67, 0.88, 1.0); // Lavender grid lines
uniform vec4 glow_color : source_color = vec4(1.0, 0.37, 0.38, 1.0); // Diffuse glow color (Sunset Orange)

uniform float grid_size = 10.0;
uniform float line_width = 0.01;
uniform float glow_intensity = 0.4; // Control how bright the glow is
uniform float glow_diffusion = 8.0; // Higher numbers keep it tighter to the horizon, lower numbers diffuse it further

uniform mat4 camera_matrix;

void sky() {
	// Project the 3D sky view direction vector onto a flat 2D plane
	vec3 world_dir = (camera_matrix * vec4(EYEDIR, 0.0)).xyz;
	
	// Calculate the diffuse horizon glow (brightest at y = 0.0)
	float horizon_glow = pow(1.0 - clamp(abs(world_dir.y), 0.0, 1.0), glow_diffusion) * glow_intensity;
	vec3 glow_rgb = glow_color.rgb * horizon_glow;
	
	// Only look at the bottom half (the floor)
	if (world_dir.y < 10.0) {
		vec2 world_plane = world_dir.xz / abs(world_dir.y);
		vec2 grid_pos = world_plane * grid_size;
		
		// Screen-space derivatives to prevent far-distance flickering
		vec2 dX = dFdx(grid_pos);
		vec2 dY = dFdy(grid_pos);
		vec2 f = max(sqrt(dX * dX + dY * dY), vec2(0.0007));
		
		// Calculate standard sharp grid lines
		vec2 grid = abs(fract(grid_pos - 0.5) - 0.5) / f;
		float line = min(grid.x, grid.y);
		float alpha = 1.0 - min(line / line_width, 1.0);
		
		// Mix the base background and lines
		vec3 base_grid_color = mix(grid_color.rgb, line_color.rgb, alpha);
		
		// Add the diffuse glow on top of the grid near the horizon
		COLOR = base_grid_color + glow_rgb;
	} else {
		// Fallback color for the upper sky dome hemisphere + the diffuse glow bleeding upward
		COLOR = grid_color.rgb + glow_rgb;
	}
}
