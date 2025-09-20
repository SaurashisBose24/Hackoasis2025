import express from "express";
import cors from "cors";
import cookieParser from "cookie-parser";
import UserRouter from "./src/routes/user.route.js";
import DataRouter from "./src/routes/data.route.js"


const app = express();

app.use(cors({origin:'http://localhost:8080',credentials:true}));

app.use(express.json());
app.use(express.urlencoded({}));
app.use(cookieParser());

app.use("/api/user", UserRouter);
app.use("/api/set",DataRouter);

export {app};