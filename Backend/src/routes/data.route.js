import { Router } from "express";
import { prediction, actual, getHistory } from "../controllers/data.controller.js";
import { verifyUser } from "../middlewares/auth.middleware.js";

const router = Router();

router.route("/prediction").post(verifyUser,prediction);
router.route("/actual").post(verifyUser,actual);
router.route("/history").post(verifyUser,getHistory)

export default router;