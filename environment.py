"""Environment: a small shop database and the tools an agent can call.

Equivalent in tau2-bench: src/tau2/domains/retail/tools.py and data_model.py
"""

import copy
import hashlib
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


class Environment:
    def __init__(self, db: dict):
        self.db = copy.deepcopy(db)

    @classmethod
    def fresh(cls) -> "Environment":
        return cls(json.loads((DATA_DIR / "db.json").read_text(encoding="utf-8")))

    def state_hash(self) -> str:
        """A fingerprint of the whole database. Two equal hashes = identical end states."""
        return hashlib.sha256(json.dumps(self.db, sort_keys=True).encode()).hexdigest()

    # ---------- tools ----------
    # Tools return strings. Errors are returned to the agent rather than raised, as a real API would.

    def find_user_id_by_email(self, email: str) -> str:
        for user_id, user in self.db["users"].items():
            if user["email"].lower() == email.lower():
                return user_id
        return "Error: user not found"

    def get_user_details(self, user_id: str) -> str:
        user = self.db["users"].get(user_id)
        return json.dumps(user) if user else "Error: user not found"

    def get_order_details(self, order_id: str) -> str:
        order = self.db["orders"].get(order_id)
        return json.dumps(order) if order else "Error: order not found"

    def get_product_details(self, product_id: str) -> str:
        product = self.db["products"].get(product_id)
        return json.dumps(product) if product else "Error: product not found"

    def list_products(self) -> str:
        """Map of product name to product ID for every product in the catalog."""
        return json.dumps({p["name"]: product_id for product_id, p in self.db["products"].items()})

    def cancel_pending_order(self, order_id: str, reason: str) -> str:
        order = self.db["orders"].get(order_id)
        if not order:
            return "Error: order not found"
        if order["status"] != "pending":
            return "Error: only pending orders can be cancelled"
        if reason not in ("no longer needed", "ordered by mistake"):
            return "Error: invalid reason"
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        return json.dumps(order)

    def exchange_delivered_item(self, order_id: str, item_id: str, new_item_id: str) -> str:
        order = self.db["orders"].get(order_id)
        if not order:
            return "Error: order not found"
        if order["status"] != "delivered":
            return "Error: only delivered orders can be exchanged"
        line = next((i for i in order["items"] if i["item_id"] == item_id), None)
        if not line:
            return "Error: item not in order"
        variants = self.db["products"][line["product_id"]]["variants"]
        if new_item_id not in variants:
            return "Error: new item must be a variant of the same product"
        if not variants[new_item_id]["available"]:
            return "Error: new item is not available"
        order["status"] = "exchange requested"
        order["exchange"] = {"from": item_id, "to": new_item_id}
        return json.dumps(order)

    # ---------- plumbing ----------

    def call_tool(self, name: str, arguments: dict) -> str:
        if name not in TOOL_NAMES:
            return f"Error: unknown tool {name}"
        try:
            return getattr(self, name)(**arguments)
        except TypeError as e:
            return f"Error: bad arguments ({e})"


def _tool(name, description, params, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
                "required": required if required is not None else list(params),
            },
        },
    }


# Tool schemas exposed to the LLM (OpenAI function-calling format).
# Descriptions must not contain real IDs from db.json, otherwise the agent can use them without a lookup.
TOOL_SCHEMAS = [
    _tool("find_user_id_by_email", "Find a user's ID from their email.", {"email": "The user's email"}),
    _tool("get_user_details", "Get a user's profile, including their order IDs.", {"user_id": "The user ID returned by find_user_id_by_email"}),
    _tool("get_order_details", "Get an order's status and items.", {"order_id": "An order ID from the user's profile"}),
    _tool("list_products", "List all products in the shop: product name → product ID.", {}),
    _tool("get_product_details", "Get a product and all its variants (item IDs, options, price, availability).", {"product_id": "A product ID from list_products or from an order's items"}),
    _tool("cancel_pending_order", "Cancel a pending order. WRITES to the database.", {"order_id": "Order ID", "reason": "'no longer needed' or 'ordered by mistake'"}),
    _tool("exchange_delivered_item", "Exchange an item in a delivered order for another variant of the same product. WRITES to the database.", {"order_id": "Order ID", "item_id": "The item ID in the order to exchange", "new_item_id": "The new variant's item ID, from get_product_details"}),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
