# For Open Policy Agent. Who is in which team comes from data.members and data.editors.
package memorbit

import rego.v1

# Everyone may use their own memories.
allow if input.space == null

# Members of a team may read what it shares.
allow if {
	input.action == "read"
	input.space in data.members[input.user_id]
}

# Editors may do everything there.
allow if input.space in data.editors[input.user_id]
