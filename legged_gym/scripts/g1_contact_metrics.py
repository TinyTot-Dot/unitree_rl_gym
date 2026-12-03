import numpy as np


def _contact_field(contact, name):
    try:
        return getattr(contact, name)
    except AttributeError:
        try:
            return contact[name]
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Rigid contact record is missing the {!r} field".format(name)
            ) from exc


def _vector3(value):
    if all(hasattr(value, axis) for axis in ("x", "y", "z")):
        return np.asarray([value.x, value.y, value.z], dtype=np.float32)
    if isinstance(value, np.void) and value.dtype.names:
        if all(axis in value.dtype.names for axis in ("x", "y", "z")):
            return np.asarray(
                [value["x"], value["y"], value["z"]], dtype=np.float32
            )
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size != 3:
        raise RuntimeError(
            "Rigid contact normal must have three components, got {}".format(
                vector.size
            )
        )
    return vector


def ground_contact_forces(env):
    forces = np.zeros((env.num_bodies, 3), dtype=np.float32)
    contacts = env.gym.get_env_rigid_contacts(env.envs[0])
    if contacts is None:
        raise RuntimeError("Isaac Gym did not return rigid contacts for the environment")

    for contact in contacts:
        body0 = int(_contact_field(contact, "body0"))
        body1 = int(_contact_field(contact, "body1"))
        if body0 == -1 and body1 >= 0:
            body_index = body1
            sign = 1.0
        elif body1 == -1 and body0 >= 0:
            body_index = body0
            sign = -1.0
        else:
            continue

        if body_index >= len(forces):
            raise RuntimeError(
                "Ground contact body index {} exceeds the actor body count {}".format(
                    body_index, len(forces)
                )
            )
        normal = _vector3(_contact_field(contact, "normal"))
        normal_force = float(_contact_field(contact, "lambda"))
        forces[body_index] += sign * normal_force * normal

    return forces
